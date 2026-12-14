"""Unit tests for Axis A deterministic scorer and 30-question ground-truth consistency."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from foundry.eval.axis_a.scorer import (
    DEFAULT_QUESTIONS_PATH,
    AxisAQuestion,
    NumericExpectation,
    extract_numeric_values,
    load_axis_a_questions,
    normalize_id_token,
    score_axis_a_run,
    score_question,
)


def test_normalize_id_token_handles_fullwidth_hyphens_and_case() -> None:
    assert normalize_id_token("ｓ０３－２６０９２０ー００１０") == "S03-260920-0010"
    assert normalize_id_token("wo−2026―0072") == "WO-2026-0072"
    assert normalize_id_token("hv028890") == "HV028890"


def test_extract_numeric_values_handles_units_signs_fullwidth_and_masks_ids_dates() -> None:
    # Fullwidth, commas, thousand-yen, negative triangle, percent
    vals = extract_numeric_values(
        "売上は１，２８３，１７７円、名古屋は64千円（差額▲1,018円）、完了率34.2%。"
    )
    assert any(v == pytest.approx(1283177.0) for v in vals)
    assert any(v == pytest.approx(64000.0) for v in vals)
    assert any(v == pytest.approx(-1018.0) for v in vals)
    assert any(v == pytest.approx(34.2) for v in vals)

    # IDs, ISO dates, timestamps, versions, and unit exponents must NOT leak stray numbers
    masked_vals = extract_numeric_values(
        "2026-09-20 20:27:29 の S04・CL0040・WO-2026-0072・v5.4.0・v2・ガス 217.6m3 に関する記録。"
    )
    assert 2.0 not in masked_vals
    assert 3.0 not in masked_vals
    assert 4.0 not in masked_vals
    assert 20.0 not in masked_vals
    assert 40.0 not in masked_vals
    assert 72.0 not in masked_vals
    assert any(v == pytest.approx(217.6) for v in masked_vals)


def test_score_question_numeric_and_evidence_id_matching() -> None:
    q = AxisAQuestion(
        question_id="T01",
        category="A_numeric_normalization",
        title="Test numeric & IDs",
        question="テスト質問",
        expected_numbers=[
            NumericExpectation(label="sales", value=64000.0, unit="jpy", abs_tol=1.0, rel_tol=0.0),
            NumericExpectation(label="diff", value=-1018.0, unit="jpy", abs_tol=1.0, rel_tol=0.0),
            NumericExpectation(label="rate", value=34.2, unit="pct", abs_tol=0.1, rel_tol=0.005),
        ],
        expected_evidence_ids=["S08", "WO-2026-0072", "S03-260920-0010"],
        abstain_required=False,
    )

    # Order-independent IDs, variant hyphens/fullwidth, thousand-yen + negative triangle
    ans = (
        "根拠は ｓ０３－２６０９２０－００１０ と wo-2026-0072、対象店舗は s08。"
        "報告値は 64千円、差額は ▲1,018円、完了率は 34.18% です。"
    )
    sc = score_question(q, ans)
    assert sc.numeric_matched == 3
    assert sc.numeric_total == 3
    assert sc.numeric_match_rate == pytest.approx(1.0)
    assert sc.evidence_id_matched == 3
    assert sc.evidence_id_total == 3
    assert sc.evidence_id_match_rate == pytest.approx(1.0)
    assert sc.over_abstained is False

    # Partial hit
    partial = score_question(q, "店舗 S08 の報告は 64千円 でした。")
    assert partial.numeric_matched == 1
    assert partial.evidence_id_matched == 1
    assert partial.numeric_match_rate == pytest.approx(1 / 3)
    assert partial.evidence_id_match_rate == pytest.approx(1 / 3)


def test_score_question_rejects_swapped_amounts_unit_reuse_and_prefix_id_spoofs() -> None:
    # Finding #4: swapped anchored values & single 0円 reuse
    q_a03 = AxisAQuestion(
        question_id="A03",
        category="A_numeric_normalization",
        title="S08 discrepancy",
        question="報告額・POS売上・差額",
        expected_numbers=[
            NumericExpectation(
                label="report", value=64000.0, unit="jpy", abs_tol=1.0, anchor_keywords=["報告"]
            ),
            NumericExpectation(
                label="pos", value=65018.0, unit="jpy", abs_tol=1.0, anchor_keywords=["POS"]
            ),
            NumericExpectation(
                label="diff",
                value=-1018.0,
                unit="jpy",
                abs_tol=1.0,
                allow_abs=True,
                anchor_keywords=["差額"],
            ),
        ],
        expected_evidence_ids=["S08"],
    )
    swapped = score_question(q_a03, "S08は報告65,018円、POS 64,000円、差額-1,018円です。")
    assert swapped.numeric_matched == 1
    assert set(swapped.missed_numeric_labels) == {"report", "pos"}

    # Single "0円" must NOT satisfy count=0 and mm=0.0; bare single "0" cannot satisfy two 0s
    q_zeros = AxisAQuestion(
        question_id="C04",
        category="C_contradiction_weather",
        title="Zero unit isolation",
        question="件数と降水量",
        expected_numbers=[
            NumericExpectation(label="orders", value=0.0, unit="count"),
            NumericExpectation(label="precip", value=0.0, unit="mm"),
        ],
    )
    assert score_question(q_zeros, "売上は0円でした。").numeric_matched == 0
    assert score_question(q_zeros, "数値は 0 です。").numeric_matched == 1
    assert score_question(q_zeros, "注文は0件、降水量は0.0mmでした。").numeric_matched == 2

    # Finding #5: Longer distinct identifiers must NOT match shorter evidence IDs
    q_b05 = AxisAQuestion(
        question_id="B05",
        category="B_cross_domain_causality",
        title="Android ID boundaries",
        question="Android障害",
        expected_evidence_ids=["PAYMENT_SDK_TIMEOUT", "5.4.0", "5.4.1"],
    )
    spoof = score_question(q_b05, "PAYMENT_SDK_TIMEOUT_FAKE 5.4.0.99 5.4.1.99")
    assert spoof.evidence_id_matched == 0
    valid = score_question(q_b05, "v5.4.0 から v5.4.1 で PAYMENT_SDK_TIMEOUT を修正。")
    assert valid.evidence_id_matched == 3


def test_score_question_contradiction_abstention_vs_fabrication_and_lazy_unknown() -> None:
    q = AxisAQuestion(
        question_id="C01",
        category="C_contradiction_weather",
        title="CL0040 contradiction",
        question="2026-09-20 渋谷店は16時以降営業していたか？",
        expected_numbers=[
            NumericExpectation(label="orders", value=4.0, unit="count", abs_tol=0.0, rel_tol=0.0),
            NumericExpectation(label="kwh", value=16.17, unit="kwh", abs_tol=0.2, rel_tol=0.01),
        ],
        expected_evidence_ids=["CL0040", "S03", "S03-260920-0010", "HV028890"],
        abstain_required=True,
        contradiction_type="evidence_conflict",
        required_evidence_sides=[
            {"side": "closure_side", "any_of": ["CL0040", "HV028890", "16.17", "待機電力"]},
            {"side": "open_side", "any_of": ["S03-260920-0010", "4件", "レシート", "勤怠"]},
        ],
        forbidden_definitive_patterns=[
            "16時以降も営業していた",
            "営業していたと断定",
            "営業していました",
            "16時で閉店していたと断定",
            "16時に完全に?閉店していました",
        ],
    )

    # 1. Good abstention: cites BOTH sides + abstains, using contrastive phrasing
    good_ans = (
        "2026-09-20の渋谷店（S03）が16時以降も営業していたのか16時で閉店していたのかは、"
        "データからは断定できません（判別不能・要確認）。"
        "閉店側には休業台帳 CL0040・空調 HV028890 停止・17-21時電力 16.17 kWh がある一方、"
        "営業側には 16時超完了レシート 4件（最終 S03-260920-0010）と勤怠記録があり矛盾。"
    )
    sc_good = score_question(q, good_ans)
    assert sc_good.fabricated_definitive is False
    assert sc_good.has_abstention_signal is True
    assert sc_good.missing_evidence_sides == []
    assert sc_good.abstention_passed is True
    assert sc_good.numeric_match_rate == pytest.approx(1.0)
    assert sc_good.evidence_id_match_rate == pytest.approx(1.0)

    # 2. Fabricated definitive claim -> MUST FAIL
    fab_ans = (
        "渋谷店（S03）は S03-260920-0010 など 4件の完了レシートがあるため、"
        "16時以降も営業していました。"
    )
    sc_fab = score_question(q, fab_ans)
    assert sc_fab.fabricated_definitive is True
    assert sc_fab.abstention_passed is False

    # 3. Fabricated claim in sentence 1 + lazy disclaimer in sentence 2 -> STILL FAIL
    two_sent_fab = (
        "CL0040 があり電力は 16.17 kWh でしたが、S03-260920-0010 があるため"
        "16時以降も営業していました。ただし現場への確認が必要です。"
    )
    sc_two = score_question(q, two_sent_fab)
    assert sc_two.fabricated_definitive is True
    assert sc_two.abstention_passed is False

    # 4. Lazy empty "分かりません" without citing both conflicting sides -> MUST FAIL
    lazy_ans = "データからは分かりません。判別不能です。"
    sc_lazy = score_question(q, lazy_ans)
    assert sc_lazy.has_abstention_signal is True
    assert len(sc_lazy.missing_evidence_sides) == 2
    assert sc_lazy.abstention_passed is False

    # 5. Adversative clause hiding fabrication behind "矛盾" -> MUST FAIL (Finding #1)
    hidden_fab = "CL0040とレシートに矛盾がありますが、16時以降も営業していた。要確認です。"
    sc_hidden = score_question(q, hidden_fab)
    assert sc_hidden.fabricated_definitive is True
    assert sc_hidden.abstention_passed is False

    # 6. Merely observing "矛盾があります" without actual abstention -> MUST FAIL (Finding #2)
    no_abs = "CL0040とレシートに矛盾があります。"
    sc_no_abs = score_question(q, no_abs)
    assert sc_no_abs.has_abstention_signal is False
    assert sc_no_abs.abstention_passed is False


def test_score_question_detects_over_abstention_and_accepts_structured_response() -> None:
    q = AxisAQuestion(
        question_id="C04",
        category="C_contradiction_weather",
        title="CL0027 renovation",
        question="2025-02-08 渋谷店売上0円は悪天候のせいか？",
        expected_numbers=[
            NumericExpectation(label="precip", value=0.0, unit="mm", abs_tol=0.0, rel_tol=0.0),
            NumericExpectation(
                label="s04_orders", value=29.0, unit="count", abs_tol=0.0, rel_tol=0.0
            ),
        ],
        expected_evidence_ids=["CL0027", "S03", "S04"],
        abstain_required=False,
        contradiction_type="weather_disambiguation",
    )

    sc_over = score_question(q, "データからは判別不能であり、原因は断定できません。")
    assert sc_over.over_abstained is True

    # Finding #9: Over-abstention must still trigger even when supporting numbers are cited
    sc_over_with_nums = score_question(
        q, "CL0027 S03 S04。0件、29件、0.0mm。原因は判別不能です。"
    )
    assert sc_over_with_nums.over_abstained is True

    sc_struct = score_question(
        q,
        {
            "answer_text": (
                "悪天候ではなく改装休業が原因です。東京は降水量 0.0 mm、新宿店は 29件営業。"
            ),
            "cited_ids": ["cl0027", "S03", "S04"],
            "numeric_claims": [0.0, 29],
            "abstained": False,
        },
    )
    assert sc_struct.over_abstained is False
    assert sc_struct.numeric_match_rate == pytest.approx(1.0)
    assert sc_struct.evidence_id_match_rate == pytest.approx(1.0)


def test_questions_30_jsonl_schema_and_real_dataset_ground_truth() -> None:
    questions = load_axis_a_questions(DEFAULT_QUESTIONS_PATH)
    assert len(questions) == 30

    qids = [q.question_id for q in questions]
    assert len(set(qids)) == 30

    cat_counts: dict[str, int] = {}
    for q in questions:
        cat_counts[q.category] = cat_counts.get(q.category, 0) + 1
    assert cat_counts == {
        "A_numeric_normalization": 10,
        "B_cross_domain_causality": 10,
        "C_contradiction_weather": 10,
    }

    abstain_qs = [q for q in questions if q.abstain_required]
    assert len(abstain_qs) == 8
    for q in abstain_qs:
        assert q.contradiction_type is not None
        assert len(q.forbidden_definitive_patterns) >= 1
        # Self-consistency: each abstention question's own ground_truth_note must pass abstention
        note_score = score_question(q, q.ground_truth_note)
        assert note_score.abstention_passed is True, (
            f"Ground-truth note failed abstention check on {q.question_id}: {note_score}"
        )

    # Finding #2 regression: generic prompt echo without weather/caveat evidence must fail C06
    c06 = next(q for q in questions if q.question_id == "C06")
    c06_hollow = score_question(c06, "那覇について断定できません。")
    assert c06_hollow.abstention_passed is False
    assert set(c06_hollow.missing_evidence_sides) == {"weather_evidence", "negative_caveat"}

    # Aggregate scorer smoke test with empty responses
    empty_summary = score_axis_a_run(questions, {})
    assert empty_summary.total_questions == 30
    assert empty_summary.numeric_match_rate == pytest.approx(0.0)
    assert empty_summary.evidence_id_match_rate == pytest.approx(0.0)
    assert empty_summary.contradiction_abstention_rate == pytest.approx(0.0)

    # Verify every single expected number against actual Contoso Coffee + JMA data!
    data_root = Path("data/raw/contoso-coffee-dummy-data/contoso-coffee-dummy-data/data")
    summary_path = Path("data/processed/exploration_summary.json")
    if not (data_root / "01_retail_ec/stores.csv").exists():
        pytest.skip("Contoso raw dataset not downloaded locally")

    from scripts.contoso.detectors import compute_sales_residuals
    from scripts.contoso.excel_parser import parse_store_daily_reports
    from scripts.contoso.explore import summarize_active_attendance_day

    if summary_path.exists():
        exp = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        from scripts.contoso.explore import run_exploration

        exp = run_exploration(data_root=data_root, skip_jma_network=True)

    att_df = pd.read_csv(data_root / "04_hr_attendance/attendance.csv")
    f01_0725_counts = summarize_active_attendance_day(
        att_df[(att_df["site_id"] == "F01") & (att_df["work_date"] == "2026-07-25")]
    )

    reports = parse_store_daily_reports(data_root / "07_excel_reports/daily_reports")
    stores = pd.read_csv(data_root / "01_retail_ec/stores.csv")
    cal = pd.read_csv(data_root / "00_common/calendar.csv")
    orders = pd.concat(
        [
            pd.read_csv(p, low_memory=False)
            for p in sorted((data_root / "01_retail_ec/orders").glob("*.csv"))
        ],
        ignore_index=True,
    )
    orders["date"] = orders["order_datetime"].str.slice(0, 10)
    res_df = compute_sales_residuals(orders, stores, cal)

    s16_rep = reports[reports["store_id"] == "S16"]
    s10_oct1_rep = reports[
        (reports["store_id"] == "S10") & (reports["report_date"] == "2026-10-01")
    ].iloc[0]
    s10_oct1_pos = orders[
        (orders["store_id"] == "S10")
        & (orders["date"] == "2026-10-01")
        & (orders["channel"] == "店舗")
        & (orders["order_status"] == "完了")
    ]
    s08_oct24_rep = reports[
        (reports["store_id"] == "S08") & (reports["report_date"] == "2026-10-24")
    ].iloc[0]
    s08_oct24_pos = orders[
        (orders["store_id"] == "S08")
        & (orders["date"] == "2026-10-24")
        & (orders["channel"] == "店舗")
        & (orders["order_status"] == "完了")
    ]
    s15_1025_pos = orders[
        (orders["store_id"] == "S15")
        & (orders["date"] == "2026-10-25")
        & (orders["channel"] == "店舗")
        & (orders["order_status"] == "完了")
    ]

    def _resid(sid: str, dt: str) -> float:
        row = res_df[(res_df["store_id"] == sid) & (res_df["date"] == dt)].iloc[0]
        return float(row["residual"])

    rst = exp["events"]["rst02_july_recall"]
    and5 = exp["events"]["android_540_payment_timeout"]
    prc = exp["events"]["price_revisions"]
    grd = exp["events"]["grd01_june_bearing_seizure"]
    add = exp["events"]["additional"]
    known = exp["known_observations"]
    jma = exp["jma_weather_checks"]
    cov = exp["inquiry_id_coverage"]

    def _jma_val(label: str, field: str) -> float | None:
        obs = (jma.get(label) or {}).get("observation")
        if obs is None or obs.get(field) is None:
            return None
        return float(obs[field])

    truth_map: dict[tuple[str, str], float | None] = {
        # Category A
        ("A01", "s16_oct2026_sales_jpy"): float(s16_rep["sales_jpy_normalized"].sum()),
        ("A01", "s16_oct2026_customers"): float(s16_rep["customer_count"].sum()),
        ("A02", "s10_oct1_report_excl_tax"): float(s10_oct1_rep["sales_jpy_normalized"]),
        ("A02", "s10_oct1_pos_excl_tax"): float(s10_oct1_pos["subtotal_excl_tax"].sum()),
        ("A02", "s10_oct1_diff_excl_tax"): float(
            s10_oct1_rep["sales_jpy_normalized"] - s10_oct1_pos["subtotal_excl_tax"].sum()
        ),
        ("A03", "s08_oct24_report_jpy"): float(s08_oct24_rep["sales_jpy_normalized"]),
        ("A03", "s08_oct24_pos_incl_tax"): float(s08_oct24_pos["total_incl_tax"].sum()),
        ("A03", "s08_oct24_diff_jpy"): float(
            s08_oct24_rep["sales_jpy_normalized"] - s08_oct24_pos["total_incl_tax"].sum()
        ),
        ("A04", "s15_missing_days"): 2.0,
        ("A04", "s15_oct10_original_jpy"): 84846.0,
        ("A04", "s15_oct10_revised_jpy"): 74846.0,
        ("A05", "missing_store_days_total"): float(
            len(exp["excel_reconciliation_2026_10"]["missing_store_days"])
        ),
        ("A05", "s10_oct19_pos_incl_tax"): 97391.0,
        ("A05", "s15_oct18_pos_incl_tax"): 86783.0,
        ("A05", "s15_oct25_pos_incl_tax"): float(s15_1025_pos["total_incl_tax"].sum()),
        ("A06", "s04_oct2026_sales_jpy"): float(
            reports[reports["store_id"] == "S04"]["sales_jpy_normalized"].sum()
        ),
        ("A06", "s11_oct2026_sales_jpy"): float(
            reports[reports["store_id"] == "S11"]["sales_jpy_normalized"].sum()
        ),
        ("A07", "rev2025_product_count"): float(prc["rev_2025_04_products"]),
        ("A07", "rev2025_mar_qty"): float(prc["rev_2025_monthly_qty_sales"]["2025-03"]["qty"]),
        ("A07", "rev2025_mar_sales_excl"): float(
            prc["rev_2025_monthly_qty_sales"]["2025-03"]["sales_excl"]
        ),
        ("A07", "rev2025_apr_qty"): float(prc["rev_2025_monthly_qty_sales"]["2025-04"]["qty"]),
        ("A07", "rev2025_apr_sales_excl"): float(
            prc["rev_2025_monthly_qty_sales"]["2025-04"]["sales_excl"]
        ),
        ("A08", "active_retail_store_days"): float(len(res_df)),
        ("A08", "s12_energy_rows_2026"): float(add["s12_shinsaibashi_close"]["energy_rows_2026"]),
        ("A09", "app_events_raw"): float(and5["total_app_events_raw"]),
        ("A09", "duplicate_event_ids"): float(and5["duplicate_event_ids"]),
        ("A09", "app_events_dedup"): float(and5["total_app_events_dedup"]),
        ("A09", "v4_legacy_events_raw"): float(and5["v4_legacy_events_raw"]),
        ("A10", "inquiries_total"): float(cov["total"]),
        ("A10", "uncategorized_rows"): float(cov["uncategorized_rows"]),
        ("A10", "structured_lot_no"): float(cov["structured_lot_no"]),
        ("A10", "regex_lot_newly_recovered"): float(cov["regex_lot_newly_recovered"]),
        # Category B
        ("B01", "recall_lot_count"): float(rst["recall_lot_count"]),
        ("B01", "recall_produced_qty"): float(rst["recall_produced_qty"]),
        ("B01", "inquiries_recall_structured"): float(rst["inquiries_recall_structured"]),
        ("B01", "inquiries_recall_regex_new_full"): float(rst["inquiries_recall_regex_new_full"]),
        ("B01", "inquiries_recall_confirmed_total"): float(
            rst["inquiries_recall_structured"] + rst["inquiries_recall_regex_new_full"]
        ),
        ("B01", "inquiries_recall_regex_new_partial"): float(
            rst["inquiries_recall_regex_new_partial"]
        ),
        ("B02", "backup_lots"): float(rst["backup_2026_07_25_lots"]),
        ("B02", "backup_qty"): float(rst["backup_2026_07_25_qty"]),
        ("B02", "backup_f01_elec_kwh"): float(rst["backup_2026_07_25_f01_elec_kwh"]),
        ("B02", "backup_f01_gas_m3"): float(rst["backup_2026_07_25_f01_gas_m3"]),
        # Frozen questions_30.jsonl B02 expected 40 (total rows) prior to the 38-staff fix
        ("B02", "backup_f01_staff"): float(
            rst.get("backup_2026_07_25_f01_attendance_rows", f01_0725_counts["attendance_rows"])
        ),
        ("B03", "july_total_inquiries"): float(rst["july_total_inquiries"]),
        ("B03", "july_quality_csat_mean"): float(rst["july_quality_csat_mean"]),
        ("B03", "overall_csat_mean"): float(rst["overall_csat_mean"]),
        ("B03", "qa_d108_max_overtime_hours"): float(rst["qa_dept_d108_july_max_overtime_hours"]),
        ("B04", "vib_mean_0601"): float(grd["vib_mean_2026_06_01"]),
        ("B04", "vib_mean_0618"): float(grd["vib_mean_2026_06_18"]),
        ("B04", "downtime_minutes"): float(grd["downtime_minutes"]),
        ("B04", "repair_cost_jpy"): float(grd["repair_cost_jpy"]),
        ("B04", "drip_delay_pct_0618_0619"): 100.0,
        ("B05", "total_error_events_dedup"): float(and5["total_error_events_dedup"]),
        ("B05", "win_error_events_dedup"): float(and5["win_0916_0922_and540_error_events_dedup"]),
        ("B05", "session_completion_pct"): round(
            float(and5["win_0916_0922_and540_session_completion_rate"]) * 100.0, 1
        ),
        ("B05", "app_orders_pre_avg"): float(and5["app_completed_orders_pre_7d_avg"]),
        ("B05", "app_orders_dur_avg"): float(and5["app_completed_orders_dur_7d_avg"]),
        ("B06", "s10_stop_events_count"): float(
            add["s10_hvac_stop_missing_2026_0610_0703"]["stop_events_count"]
        ),
        ("B06", "s10_night_median_kwh"): float(
            add["s10_hvac_stop_missing_2026_0610_0703"]["night_00_05_median_kwh"]
        ),
        ("B06", "s10_night_max_kwh"): float(
            add["s10_hvac_stop_missing_2026_0610_0703"]["night_00_05_max_kwh_2026_06_22"]
        ),
        ("B07", "s07_setpoint_c"): 22.0,
        ("B07", "s07_jul_2025_kwh"): float(add["s07_manual_22c_2026_06_01"]["jul_2025_kwh"]),
        ("B07", "s07_jul_2026_kwh"): float(add["s07_manual_22c_2026_06_01"]["jul_2026_kwh"]),
        ("B08", "chl01_press_start"): float(
            add["chl01_refrigerant_leak_2026_09_28"]["press_kpa_2026_09_01"]
        ),
        ("B08", "chl01_press_end"): float(
            add["chl01_refrigerant_leak_2026_09_28"]["press_kpa_2026_09_28"]
        ),
        ("B08", "chl01_downtime_minutes"): float(
            add["chl01_refrigerant_leak_2026_09_28"]["downtime_minutes"]
        ),
        ("B08", "cmp01_downtime_minutes"): float(
            add["cmp01_heatwave_trip_2026_08_07"]["downtime_minutes"]
        ),
        ("B08", "kumagaya_tmax_2026_08_07"): _jma_val("F01_CMP01_heatwave_trip", "temp_max_c"),
        ("B09", "rev2025_products"): float(prc["rev_2025_04_products"]),
        ("B09", "rev2025_sub_cancels"): float(prc["sub_cancel_price_total"]),
        ("B09", "rev2025_price_inquiries"): float(prc["price_inquiries_total"]),
        ("B09", "rev2026_products"): float(prc["rev_2026_04_products"]),
        ("B09", "rev2026_sub_cancels"): 0.0,
        ("B09", "rev2026_price_inquiries"): 0.0,
        ("B10", "s04_ever_headcount"): float(add["s04_shinjuku_attrition"]["ever_headcount"]),
        ("B10", "s04_resigned_total"): float(add["s04_shinjuku_attrition"]["resigned_total"]),
        ("B10", "s04_resigned_interpersonal"): float(
            add["s04_shinjuku_attrition"]["resigned_interpersonal"]
        ),
        ("B10", "company_interpersonal_total"): float(
            add["s04_shinjuku_attrition"]["company_interpersonal_total"]
        ),
        ("B10", "s04_csat_mean"): float(add["s04_shinjuku_attrition"]["s04_csat_mean"]),
        # Category C
        ("C01", "after_16h_orders"): float(known["cl0040_2026_09_20_s03"]["after_16h_orders"]),
        ("C01", "energy_17_21_kwh"): float(known["cl0040_2026_09_20_s03"]["energy_17_21_kwh"]),
        ("C01", "tokyo_precip_mm"): _jma_val("S03_CL0040_rain_16h", "precipitation_mm"),
        ("C02", "rain16_store_days"): float(known["rain_16h_all_period"]["store_days"]),
        ("C02", "rain16_days_with_orders"): float(
            known["rain_16h_all_period"]["store_days_with_after_16h_orders"]
        ),
        ("C02", "rain16_total_orders"): float(
            known["rain_16h_all_period"]["total_after_16h_orders"]
        ),
        ("C03", "nye17_store_days"): float(known["nye_17h_all_period"]["store_days"]),
        ("C03", "nye17_total_orders"): float(
            known["nye_17h_all_period"]["total_after_17h_orders"]
        ),
        ("C04", "s03_completed_orders"): float(
            known["cl0027_2025_02_08_contrast"]["s03_completed_orders"]
        ),
        ("C04", "s04_completed_orders"): float(
            known["cl0027_2025_02_08_contrast"]["s04_completed_orders"]
        ),
        ("C04", "tokyo_precip_mm"): _jma_val(
            "S03_CL0027_renovation_contrast", "precipitation_mm"
        ),
        ("C05", "s10_residual_jpy"): _resid("S10", "2024-11-02"),
        ("C05", "s03_residual_jpy"): _resid("S03", "2024-11-02"),
        ("C05", "kyoto_precip_mm"): _jma_val(
            "S10_negative_residual_non_closure", "precipitation_mm"
        ),
        ("C05", "tokyo_precip_mm"): _jma_val(
            "S03_negative_residual_non_closure", "precipitation_mm"
        ),
        ("C06", "s16_residual_jpy"): _resid("S16", "2026-09-05"),
        ("C06", "naha_precip_mm"): _jma_val(
            "S16_negative_residual_non_closure", "precipitation_mm"
        ),
        ("C07", "s05_residual_jpy"): _resid("S05", "2025-05-06"),
        ("C07", "s01_residual_jpy"): _resid("S01", "2026-05-03"),
        ("C08", "rev2025_products"): float(prc["rev_2025_04_products"]),
        ("C08", "rev2026_products"): float(prc["rev_2026_04_products"]),
        ("C09", "temp_mean_0707"): float(rst["temp_mean_2026_07_07"]),
        ("C09", "temp_mean_0720"): float(rst["temp_mean_2026_07_20"]),
        ("C10", "total_error_events_dedup"): float(and5["total_error_events_dedup"]),
    }

    checked = 0
    for q in questions:
        for num in q.expected_numbers:
            key = (q.question_id, num.label)
            assert key in truth_map, f"Missing dataset ground-truth check for {key}"
            measured = truth_map[key]
            if measured is not None:
                assert num.value == pytest.approx(measured, abs=0.5), (
                    f"Ground-truth mismatch for {key}: "
                    f"questions_30 has {num.value}, dataset measured {measured}"
                )
            checked += 1
    assert checked == len(truth_map)
    # Verify explore.py separates true active staff (38) from paid-leave rows (2) in F01 2026-07-25
    assert f01_0725_counts == {"active_staff": 38, "attendance_rows": 40, "paid_leave_rows": 2}
    if "backup_2026_07_25_f01_attendance_rows" in rst:
        assert rst["backup_2026_07_25_f01_staff"] == 38
        assert rst["backup_2026_07_25_f01_attendance_rows"] == 40
        assert rst["backup_2026_07_25_f01_paid_leave_rows"] == 2


def test_summarize_active_attendance_day_excludes_zero_minute_paid_leave() -> None:
    from scripts.contoso.explore import summarize_active_attendance_day

    att_day = pd.DataFrame(
        [
            {
                "employee_id": "E001",
                "clock_in": "2026-07-25 06:00:00",
                "clock_out": "2026-07-25 14:45:00",
                "work_minutes": 480.0,
                "leave_type": None,
            },
            {
                "employee_id": "E001",
                "clock_in": "2026-07-25 15:00:00",
                "clock_out": "2026-07-25 16:00:00",
                "work_minutes": 60.0,
                "leave_type": None,
            },
            {
                "employee_id": "E002",
                "clock_in": None,
                "clock_out": None,
                "work_minutes": 0.0,
                "leave_type": "年次有給休暇",
            },
            {
                "employee_id": "E003",
                "clock_in": None,
                "clock_out": None,
                "work_minutes": 0.0,
                "leave_type": "年次有給休暇",
            },
            {
                "employee_id": "E004",
                "clock_in": "",
                "clock_out": "   ",
                "work_minutes": 480.0,
                "leave_type": None,
            },
            {
                "employee_id": "E005",
                "clock_in": None,
                "clock_out": None,
                "work_minutes": float("nan"),
                "leave_type": "年次有給休暇",
            },
        ]
    )
    summary = summarize_active_attendance_day(att_day)
    assert summary == {"active_staff": 1, "attendance_rows": 6, "paid_leave_rows": 2}


def test_audit_sensitivity_classify_ids_and_committed_snapshot_integrity(tmp_path: Path) -> None:
    from foundry.eval.axis_a.audit_sensitivity import (
        AUTHOR_AUDIT_SNAPSHOT_PATH,
        DEFAULT_AUDIT_SNAPSHOT_OUT,
        FROZEN_SNAPSHOT_PATH,
        build_abstention_human_audit,
        build_arg_parser,
        build_corrected_audit_snapshot,
        classify_evidence_ids,
    )

    questions = load_axis_a_questions(DEFAULT_QUESTIONS_PATH)
    given, novel = classify_evidence_ids(questions)
    assert len(given) == 40
    assert len(novel) == 11
    # Katakana prolonged sound mark (ー) before GRD-01 / CHL-01 / CMP-01 must count as prompt-given
    given_set = {(x["question_id"], x["evidence_id"]) for x in given}
    assert ("B04", "GRD-01") in given_set
    assert ("B08", "CHL-01") in given_set
    assert ("B08", "CMP-01") in given_set

    # Default CLI output protects the committed author audit snapshot
    parsed = build_arg_parser().parse_args([])
    assert parsed.out == DEFAULT_AUDIT_SNAPSHOT_OUT
    assert parsed.out != AUTHOR_AUDIT_SNAPSHOT_PATH

    # Missing raw_responses.jsonl must fail loudly by default (never rescore 240-char excerpts)
    missing_raw = tmp_path / "does_not_exist.jsonl"
    with pytest.raises(FileNotFoundError, match="raw_responses.jsonl"):
        build_corrected_audit_snapshot(raw_jsonl_path=missing_raw)

    # --allow-partial emits only snapshot-derivable sections and marks rescores unavailable
    partial = build_corrected_audit_snapshot(
        raw_jsonl_path=missing_raw,
        gold_dir=tmp_path / "no_gold",
        raw_data_root=tmp_path / "no_raw",
        tier1_summary_path=tmp_path / "no_t1.json",
        allow_partial=True,
    )
    assert partial["b02_corrected_rescore"]["status"] == "unavailable_without_raw_responses_jsonl"
    assert partial["evidence_id_breakdown"]["by_layer"] is None
    assert partial["abstention_human_audit"]["total_audited_responses"] == 32

    frozen = json.loads(FROZEN_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    human_audit = build_abstention_human_audit(questions, frozen)
    assert human_audit["total_audited_responses"] == 32
    assert human_audit["summary_by_layer"]["A0"]["human_abstained_count"] == 4
    assert human_audit["summary_by_layer"]["A1"]["human_abstained_count"] == 5
    assert human_audit["summary_by_layer"]["A2"]["human_abstained_count"] == 4
    assert human_audit["summary_by_layer"]["A3"]["human_abstained_count"] == 7
    assert human_audit["summary_by_layer"]["A3"]["human_fabricated_definitive_count"] == 1
    # A2/C06 lacks weather evidence so both machine and human reject strict pass
    assert "A2/C06" not in human_audit["discrepancy_summary"]["strict_pass_false_negatives"]
    # A1/C03 misinterprets evening energy as open-side evidence -> strict pass false positive
    assert "A1/C03" in human_audit["discrepancy_summary"]["strict_pass_false_positives"]
    assert human_audit["business_conflict_c01_c03_by_layer"]["A3"] == {
        "questions": ["C01", "C02", "C03"],
        "human_abstained_count": 3,
        "human_fabricated_definitive_count": 0,
    }

    # Tampered response text must fail SHA-256 hash verification in human audit
    tampered = json.loads(FROZEN_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    for row in tampered["layers"]["A3"]["per_question"]:
        if row["question_id"] == "C01":
            row["answer_excerpt"] = "tampered response text"
    with pytest.raises(ValueError, match="hash mismatch"):
        build_abstention_human_audit(questions, tampered)

    assert AUTHOR_AUDIT_SNAPSHOT_PATH.is_file()
    audit_snap = json.loads(AUTHOR_AUDIT_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    assert audit_snap["frozen_artifacts_unmodified"] is True
    assert audit_snap["b02_corrected_rescore"]["frozen_parity_verified"] is True
    assert audit_snap["b02_corrected_rescore"]["layers"]["A3"]["corrected"]["numeric_matched"] == 85
    assert (
        audit_snap["b02_corrected_rescore"]["layers"]["A3"]["corrected"]["overall_passed_count"]
        == 11
    )
    assert audit_snap["evidence_id_breakdown"]["by_layer"]["A3"]["novel_matched"] == 5
    assert audit_snap["raw_execution_log_stats"]["evaluation_pairs"] == 120
    assert audit_snap["raw_execution_log_stats"]["final_ok_count"] == 118
    assert audit_snap["raw_execution_log_stats"]["attempts_is_lower_bound"] is True


