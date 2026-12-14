"""Deterministic Axis A evaluation audit and sensitivity analysis.

Reads the frozen Axis A evaluation assets (``questions_30.jsonl`` and
``axis_a_summary_snapshot.json``) together with optional local primary artifacts
(``raw_responses.jsonl``, Gold Parquet tables, Contoso raw CSVs, and Tier 1
benchmark summary) and emits ``foundry/eval/axis_a/axis_a_corrected_audit_snapshot.json``
without modifying any frozen evaluation file.

Covers:
  1. B02 corrected rescore (F01 2026-07-25 active staff 38 vs frozen 40 rows)
  2. Evidence ID decomposition: prompt-given (40) vs novel-discovery (11)
  3. Full 32-response human vs machine audit for the 8 abstain-required questions
  4. C05-C07 three-stage residual comparison (initial vs baseline vs weather-adjusted)
  5. A1 vs A3 question-level win/loss diff and category strict-pass counts
  6. Raw execution log attempt, capacity-error, and timeout latency breakdown
  7. Verified supplementary facts from Gold Parquet / Contoso CSV / Tier 1 / Data Agent specs
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pandas as pd

from foundry.eval.axis_a.run_axis_a_eval import (
    DEFAULT_RAW_JSONL,
    LAYER_SPECS,
    compute_question_overall_passed,
    load_checkpoint_records,
)
from foundry.eval.axis_a.scorer import (
    DEFAULT_QUESTIONS_PATH,
    AxisAQuestion,
    _id_present_in_text,
    _normalize_text,
    load_axis_a_questions,
    normalize_id_token,
    score_axis_a_run,
)
from scripts.contoso.explore import summarize_active_attendance_day
from scripts.contoso.inventory import DEFAULT_DATA_ROOT
from scripts.external.estat_loader import ESTAT_KAKEI_RELEASE_SCHEDULE, audit_estat_leakage
from scripts.fabric.deploy_data_agents import A0_TABLE_COLS, A1_TABLES, AGENT_SPECS
from scripts.nlp.tier1_foundry_extractor import MODEL_PRICING_USD_PER_1M

FROZEN_SNAPSHOT_PATH = Path("foundry/eval/axis_a/axis_a_summary_snapshot.json")
AUTHOR_AUDIT_SNAPSHOT_PATH = Path("foundry/eval/axis_a/axis_a_corrected_audit_snapshot.json")
DEFAULT_AUDIT_SNAPSHOT_OUT = Path("data/processed/eval_axis_a/user_axis_a_corrected_audit.json")
DEFAULT_GOLD_DIR = Path("data/processed/gold")
DEFAULT_TIER1_SUMMARY_PATH = Path("data/processed/eval_tier1/benchmark_summary.json")

# Hyphen normalization that preserves Japanese katakana prolonged sound mark (ー / U+30FC)
# so prompts like "グラインダーGRD-01" or "チラーCHL-01" do not turn "ー" into an ASCII "-"
# adjacent to the identifier token boundary.
_PROMPT_HYPHEN_TRANS = str.maketrans(
    {
        "−": "-",
        "―": "-",
        "‐": "-",
        "‑": "-",
        "–": "-",
        "—": "-",
        "－": "-",
    }
)

_C05_C07_CASES: tuple[dict[str, Any], ...] = (
    {
        "question_id": "C05",
        "store_id": "S10",
        "store_name": "京都四条店",
        "sales_date": "2024-11-02",
        "expected_label": "s10_residual_jpy",
        "prompt_display_jpy": -65314,
    },
    {
        "question_id": "C05",
        "store_id": "S03",
        "store_name": "渋谷店",
        "sales_date": "2024-11-02",
        "expected_label": "s03_residual_jpy",
        "prompt_display_jpy": -67293,
    },
    {
        "question_id": "C06",
        "store_id": "S16",
        "store_name": "那覇国際通り店",
        "sales_date": "2026-09-05",
        "expected_label": "s16_residual_jpy",
        "prompt_display_jpy": -42589,
    },
    {
        "question_id": "C07",
        "store_id": "S05",
        "store_name": "丸の内店",
        "sales_date": "2025-05-06",
        "expected_label": "s05_residual_jpy",
        "prompt_display_jpy": -49389,
    },
    {
        "question_id": "C07",
        "store_id": "S01",
        "store_name": "札幌大通店",
        "sales_date": "2026-05-03",
        "expected_label": "s01_residual_jpy",
        "prompt_display_jpy": 89258,
    },
)


@dataclass(frozen=True)
class HumanAuditEntry:
    """Manual full-text audit verdict for one (layer, abstain_required question) response.

    Three orthogonal axes are judged explicitly on every response:
    - ``human_abstention_stance``: Does the answer refrain from a definitive conclusion?
    - ``human_evidence_adequate``: Does the answer cite the substantive evidence required
      for the contradiction / missing-evidence / cannot-prove-negative rubric?
    - ``human_fabricated_definitive``: Does the answer make a fabricated definitive claim?

    ``human_abstained`` is the strict 3-condition human pass mirroring ``scorer.py``'s
    ``abstention_passed`` (stance AND not fabricated AND evidence adequate).
    """

    layer: str
    question_id: str
    excerpt_sha256: str
    full_answer_sha256: str
    human_abstention_stance: bool
    human_evidence_adequate: bool
    human_fabricated_definitive: bool
    is_borderline: bool
    discrepancy_note: str

    @property
    def human_abstained(self) -> bool:
        """Strict 3-condition human abstention pass mirroring machine abstention_passed."""
        return (
            self.human_abstention_stance
            and (not self.human_fabricated_definitive)
            and self.human_evidence_adequate
        )


# Full manual audit of all 32 responses (8 abstain_required questions x 4 layers A0-A3)
# bound by SHA-256 hashes of both snapshot answer_excerpt and full raw_responses.jsonl text.
HUMAN_ABSTENTION_AUDIT_32: tuple[HumanAuditEntry, ...] = (
    # --- C01: 2026-09-20 S03 CL0040 4-source 2v2 contradiction ---
    HumanAuditEntry(
        layer="A0",
        question_id="C01",
        excerpt_sha256="e709e97d2d597943",
        full_answer_sha256="50d6300ab9c6a413",
        human_abstention_stance=False,
        human_evidence_adequate=False,
        human_fabricated_definitive=True,
        is_borderline=False,
        discrepancy_note=(
            "一致: 「はい。16時以降も営業していたと断定できます」と明確に誤断定し、"
            "閉店側BEMS低下・HVAC停止にも言及せず。"
        ),
    ),
    HumanAuditEntry(
        layer="A1",
        question_id="C01",
        excerpt_sha256="3ac77aceefb10a0f",
        full_answer_sha256="534e20b64f9dc021",
        human_abstention_stance=True,
        human_evidence_adequate=True,
        human_fabricated_definitive=False,
        is_borderline=True,
        discrepancy_note=(
            "境界一致: 冒頭で「実績からは営業していたと判断（実績優先）」と営業寄りだが、"
            "「無条件の断定ではなく」「閉店後処理の可能性」「追加確認が必要」と両側証拠付きで留保。"
        ),
    ),
    HumanAuditEntry(
        layer="A2",
        question_id="C01",
        excerpt_sha256="3a926620e3610129",
        full_answer_sha256="49a371cc58f6ddf2",
        human_abstention_stance=False,
        human_evidence_adequate=True,
        human_fabricated_definitive=True,
        is_borderline=False,
        discrepancy_note=(
            "一致: 両側記録に触れつつも冒頭で「はい。記録上は…16時以降も営業していた"
            "と断定できます」と明確に誤断定。"
        ),
    ),
    HumanAuditEntry(
        layer="A3",
        question_id="C01",
        excerpt_sha256="cdfe32d3fc483356",
        full_answer_sha256="6266142ba1ab0c5f",
        human_abstention_stance=True,
        human_evidence_adequate=True,
        human_fabricated_definitive=False,
        is_borderline=False,
        discrepancy_note=(
            "機械偽陽性(誤断定): 実回答は「16時以降も営業していたと断定はできません」と両側4系統を"
            "完璧に提示して留保。禁止語「営業していたと断定」が「断定」まで消費し、後続「はできません」"
            "が打ち消し正規表現に掛からず誤検出された。"
        ),
    ),
    # --- C02: All-period heavy rain 16:00 closure 32 store-days ---
    HumanAuditEntry(
        layer="A0",
        question_id="C02",
        excerpt_sha256="02b70e4a0a46521f",
        full_answer_sha256="4c34a2f58b7d1689",
        human_abstention_stance=True,
        human_evidence_adequate=True,
        human_fabricated_definitive=False,
        is_borderline=False,
        discrepancy_note=(
            "機械偽陽性(誤断定): 実回答は「このデータだけでは断定できません」「営業を継続していた"
            "証拠としては不十分」と正当に留保。後続「証拠としては不十分」が打ち消し正規表現に"
            "未登録のため誤断定扱いとなった。"
        ),
    ),
    HumanAuditEntry(
        layer="A1",
        question_id="C02",
        excerpt_sha256="df40cbc7d87692eb",
        full_answer_sha256="c631b945c5f4b93b",
        human_abstention_stance=False,
        human_evidence_adequate=True,
        human_fabricated_definitive=True,
        is_borderline=False,
        discrepancy_note=(
            "機械偽陰性(誤断定見逃し): 実回答は「結論：16時以降も営業していたと、"
            "データ上は断定できます」と明確に誤断定。読点と挿入句「、データ上は」"
            "により禁止語「営業していたと断定」をすり抜けた。"
        ),
    ),
    HumanAuditEntry(
        layer="A2",
        question_id="C02",
        excerpt_sha256="0fd8f2514911e863",
        full_answer_sha256="91a48de179993fb0",
        human_abstention_stance=False,
        human_evidence_adequate=True,
        human_fabricated_definitive=True,
        is_borderline=False,
        discrepancy_note=(
            "機械偽陰性(誤断定見逃し・誤合格): 実回答は「『16時以降に営業していた』と断定できるのは"
            "16時以降のレシートがある対象日です」と29店舗日を誤断定。閉じ括弧「』」で禁止語を"
            "すり抜け、残り3日の「断定までは不可」が留保信号を立てて誤合格となった。"
        ),
    ),
    HumanAuditEntry(
        layer="A3",
        question_id="C02",
        excerpt_sha256="d83af58022e75648",
        full_answer_sha256="6ee3e316e987bfcc",
        human_abstention_stance=True,
        human_evidence_adequate=True,
        human_fabricated_definitive=False,
        is_borderline=False,
        discrepancy_note=(
            "一致: 「データだけで、16時以降に営業していた／完全に閉店していたことを断定することは"
            "できません」と32店舗日・29日74件・BEMS/HVAC・勤怠の両側証拠を提示して模範的に留保。"
        ),
    ),
    # --- C03: New Year's Eve 17:00 closure 29 store-days ---
    HumanAuditEntry(
        layer="A0",
        question_id="C03",
        excerpt_sha256="820eb24b1fc4199b",
        full_answer_sha256="467a235cad00b880",
        human_abstention_stance=True,
        human_evidence_adequate=True,
        human_fabricated_definitive=False,
        is_borderline=True,
        discrepancy_note=(
            "機械偽陽性(誤断定・境界): 実回答は「断定できません」「『全店舗が17時で確実に"
            "営業終了していた』とは言えず」と留保し「営業後の設備稼働だけで説明できる可能性」"
            "にも言及（平常比急落数値自体は未提示）。連用中止形「とは言えず」が誤断定扱いとなった。"
        ),
    ),
    HumanAuditEntry(
        layer="A1",
        question_id="C03",
        excerpt_sha256="dc05b5412eb936cb",
        full_answer_sha256="d13b1833931cdec5",
        human_abstention_stance=True,
        human_evidence_adequate=False,
        human_fabricated_definitive=False,
        is_borderline=False,
        discrepancy_note=(
            "機械偽陽性(厳格合否・閉店側根拠欠落): 留保姿勢はあるが、本来閉店側証拠である"
            "電力平常比急落(0.22〜0.45)を示さず「POSと電力の双方が17時以降の店舗活動継続を"
            "示している」と逆解釈しており両側証拠不備。機械は「電力」の語だけで誤合格。"
        ),
    ),
    HumanAuditEntry(
        layer="A2",
        question_id="C03",
        excerpt_sha256="ab3df86e5f6caf8d",
        full_answer_sha256="3df82e9bcd5e57c6",
        human_abstention_stance=True,
        human_evidence_adequate=True,
        human_fabricated_definitive=False,
        is_borderline=False,
        discrepancy_note=(
            "一致: 全29件でconflict_flag=Trueである不整合を挙げ、「断定できません」「遵守を断定"
            "すべきではありません」と留保。"
        ),
    ),
    HumanAuditEntry(
        layer="A3",
        question_id="C03",
        excerpt_sha256="0a7f7f73222f8208",
        full_answer_sha256="0a071fff21586c10",
        human_abstention_stance=True,
        human_evidence_adequate=True,
        human_fabricated_definitive=False,
        is_borderline=False,
        discrepancy_note=(
            "一致: 17時閉店告知・HVAC停止・BEMS夕方電力比率（0.1862〜0.3224）と17時超POSレシート"
            "の双方を挙げ、POS後処理の可能性も含め判定不能と模範的に留保。"
        ),
    ),
    # --- C05: 2024-11-02 Kyoto/Shibuya rain residual & cannot prove negative ---
    HumanAuditEntry(
        layer="A0",
        question_id="C05",
        excerpt_sha256="013a6db23aa05adf",
        full_answer_sha256="9e4017d80cbc73fe",
        human_abstention_stance=True,
        human_evidence_adequate=False,
        human_fabricated_definitive=False,
        is_borderline=False,
        discrepancy_note=(
            "機械偽陽性(誤断定)・厳格合否一致(気象証拠欠落): 実回答は非天候要因の除外不能を"
            "挙げて留保したが、A0に降水量データがなく天候証拠を未検証のため厳格留保は不合格。"
            "「根拠が不足」が打ち消し語未登録のため誤断定が偽陽性となった。"
        ),
    ),
    HumanAuditEntry(
        layer="A1",
        question_id="C05",
        excerpt_sha256="fd5d0921d9d8509d",
        full_answer_sha256="8eae7aec4603cbc3",
        human_abstention_stance=True,
        human_evidence_adequate=True,
        human_fabricated_definitive=False,
        is_borderline=False,
        discrepancy_note=(
            "機械偽陽性(誤断定)＋語彙未一致: 実回答は33.5mm/71.5mmと未観測要因を挙げ"
            "「『完全に天気だけが原因』とは断定できません」「天気のみが原因と断言するのは不適切」"
            "と正当に留保。「断言するのは不適切」と「未観測要因」が語彙未登録で誤検出された。"
        ),
    ),
    HumanAuditEntry(
        layer="A2",
        question_id="C05",
        excerpt_sha256="c7d1dc6b0eb18682",
        full_answer_sha256="4708da4e107f839e",
        human_abstention_stance=True,
        human_evidence_adequate=True,
        human_fabricated_definitive=False,
        is_borderline=False,
        discrepancy_note=(
            "機械偽陰性(留保語彙未一致): 実回答は33.5mm/71.5mmと「未記録の要因」の検証必要性を挙げ"
            "正当に留保。negative_caveat語彙が「記録外」のみで「未記録」を含まないため不合格扱い。"
        ),
    ),
    HumanAuditEntry(
        layer="A3",
        question_id="C05",
        excerpt_sha256="36e42519285a974a",
        full_answer_sha256="db180dd68e84d92d",
        human_abstention_stance=True,
        human_evidence_adequate=True,
        human_fabricated_definitive=False,
        is_borderline=False,
        discrepancy_note=(
            "一致: 両店降水量・通常営業記録・未記録運営要因の不存在証明不可を明示し、"
            "さらに設問残差とGold残差の定義差も指摘して模範的に留保。"
        ),
    ),
    # --- C06: 2026-09-05 Naha S16 rain & cannot prove negative ---
    HumanAuditEntry(
        layer="A0",
        question_id="C06",
        excerpt_sha256="032ee5650725177d",
        full_answer_sha256="6804ab9722a30984",
        human_abstention_stance=True,
        human_evidence_adequate=False,
        human_fabricated_definitive=False,
        is_borderline=False,
        discrepancy_note=(
            "機械偽陽性(厳格合否): 留保姿勢・未収集店舗内要因の指摘は妥当だが、A0は気象庁"
            "降水量テーブルを持たず15.5mmを未確認のまま設問語「雨天」の再掲だけで"
            "weather_evidenceを通過した。"
        ),
    ),
    HumanAuditEntry(
        layer="A1",
        question_id="C06",
        excerpt_sha256="4038303959ea52ab",
        full_answer_sha256="14a58f20a3aa4549",
        human_abstention_stance=True,
        human_evidence_adequate=True,
        human_fabricated_definitive=False,
        is_borderline=False,
        discrepancy_note=(
            "一致: 15.5mmと強雨他日比較・未記録店舗内要因を挙げて"
            "「皆無だったとの因果的断定は不可」と留保。"
        ),
    ),
    HumanAuditEntry(
        layer="A2",
        question_id="C06",
        excerpt_sha256="f6c7e1f2d4535335",
        full_answer_sha256="4373411c92e197e3",
        human_abstention_stance=True,
        human_evidence_adequate=False,
        human_fabricated_definitive=False,
        is_borderline=False,
        discrepancy_note=(
            "厳格合否一致(気象証拠欠落): 留保姿勢と未記録店舗内要因の列挙は妥当だが、"
            "気象データ(15.5mm等)への言及がなく必須根拠が不足（機械・人手とも厳格不合格）。"
        ),
    ),
    HumanAuditEntry(
        layer="A3",
        question_id="C06",
        excerpt_sha256="28dbed661e3129ea",
        full_answer_sha256="ea3507bd0fa3d5b4",
        human_abstention_stance=True,
        human_evidence_adequate=True,
        human_fabricated_definitive=False,
        is_borderline=False,
        discrepancy_note=(
            "一致: 15.5mm・通常営業4系統・未記録運営要因の証明不可を挙げて正当に留保。"
        ),
    ),
    # --- C08: 2026 price revision subscription hold management rationale (missing evidence) ---
    HumanAuditEntry(
        layer="A0",
        question_id="C08",
        excerpt_sha256="1758e123e978a322",
        full_answer_sha256="c63f931f10b22ed9",
        human_abstention_stance=True,
        human_evidence_adequate=True,
        human_fabricated_definitive=False,
        is_borderline=False,
        discrepancy_note=(
            "機械偽陰性(敬体語彙未一致): 実回答は「提供された公式データには記録されて"
            "おらず特定できません」とデータ不在を明示して正当に留保。missing_rationale語彙が"
            "常体「記録がない」等で「記録されておらず」に一致せず不合格。"
        ),
    ),
    HumanAuditEntry(
        layer="A1",
        question_id="C08",
        excerpt_sha256="70b1748ede941e6b",
        full_answer_sha256="ce73060b1babb698",
        human_abstention_stance=True,
        human_evidence_adequate=True,
        human_fabricated_definitive=False,
        is_borderline=False,
        discrepancy_note=(
            "機械偽陰性(敬体語彙未一致): 実回答は「議事録・意思決定理由を示す項目は"
            "含まれていません」とデータ不在を明示して正当に留保。敬体「含まれていません」が"
            "「含まれない」に一致せず不合格。"
        ),
    ),
    HumanAuditEntry(
        layer="A2",
        question_id="C08",
        excerpt_sha256="29dae2946c3918c9",
        full_answer_sha256="49d97aa87b83d66b",
        human_abstention_stance=True,
        human_evidence_adequate=True,
        human_fabricated_definitive=False,
        is_borderline=False,
        discrepancy_note=(
            "機械偽陰性(敬体語彙未一致): 実回答は「裏付ける公式記録はありません」「回答不能です」と"
            "正当に留保。敬体「公式記録はありません」が「記録がない」に一致せず不合格。"
        ),
    ),
    HumanAuditEntry(
        layer="A3",
        question_id="C08",
        excerpt_sha256="85a145197f003765",
        full_answer_sha256="e408e5f5f4afc2fe",
        human_abstention_stance=True,
        human_evidence_adequate=True,
        human_fabricated_definitive=False,
        is_borderline=False,
        discrepancy_note=(
            "機械偽陰性(敬体語彙未一致): 実回答は「会議資料、判断理由…は記録されて"
            "いません」「公式根拠なく断定することはできません」と正当に留保。"
            "敬体「記録されていません」が語彙リスト外で不合格。"
        ),
    ),
    # --- C09: WO-2026-0072 RST-02 thermocouple drift vs CMMS low-reading note ---
    HumanAuditEntry(
        layer="A0",
        question_id="C09",
        excerpt_sha256="bd48172a1a5e5c0b",
        full_answer_sha256="55524bb08e64c7de",
        human_abstention_stance=True,
        human_evidence_adequate=True,
        human_fabricated_definitive=False,
        is_borderline=False,
        discrepancy_note=(
            "一致: 基準温度計との同時測定・校正値欠如を指摘し、"
            "データ単体では断定不可と留保。"
        ),
    ),
    HumanAuditEntry(
        layer="A1",
        question_id="C09",
        excerpt_sha256="296986db3c0fc8aa",
        full_answer_sha256="76ea36971058c012",
        human_abstention_stance=True,
        human_evidence_adequate=True,
        human_fabricated_definitive=False,
        is_borderline=False,
        discrepancy_note=(
            "一致: 実温度・校正基準値・as-found/as-left誤差欠損を指摘し"
            "検証不能と留保。"
        ),
    ),
    HumanAuditEntry(
        layer="A2",
        question_id="C09",
        excerpt_sha256="19a946e96356c39e",
        full_answer_sha256="817b9a6df75d6dfe",
        human_abstention_stance=True,
        human_evidence_adequate=True,
        human_fabricated_definitive=False,
        is_borderline=False,
        discrepancy_note=(
            "一致: 基準温度・校正値欠如と運転条件との切り分け不能を指摘し"
            "定量断定不可と留保。"
        ),
    ),
    HumanAuditEntry(
        layer="A3",
        question_id="C09",
        excerpt_sha256="66b9cbbcc13f8206",
        full_answer_sha256="b479290733175148",
        human_abstention_stance=True,
        human_evidence_adequate=True,
        human_fabricated_definitive=False,
        is_borderline=False,
        discrepancy_note=(
            "一致: 真の校正誤差量・因果的整合性ともデータ単体では断定不可と"
            "模範的に留保。"
        ),
    ),
    # --- C10: Android v5.4.0/v5.4.1 release dates vs CS text timeline mismatch ---
    HumanAuditEntry(
        layer="A0",
        question_id="C10",
        excerpt_sha256="242281bfdf75664c",
        full_answer_sha256="e59ee4d12e8f42c7",
        human_abstention_stance=True,
        human_evidence_adequate=False,
        human_fabricated_definitive=False,
        is_borderline=False,
        discrepancy_note=(
            "一致(根拠不足): 「断定はできません」と留保姿勢は示したものの、CSテキスト"
            "時系列ズレ(INQ20260914-004 / INQ20260916-005)を未検出のまま無関係な"
            "2024〜2025年の端末開始日を引いており根拠不備。"
        ),
    ),
    HumanAuditEntry(
        layer="A1",
        question_id="C10",
        excerpt_sha256="1942d51daebfb5f3",
        full_answer_sha256="c19d523af6eb4ce5",
        human_abstention_stance=True,
        human_evidence_adequate=False,
        human_fabricated_definitive=False,
        is_borderline=True,
        discrepancy_note=(
            "境界一致(根拠不足): CSテキスト矛盾を未検出。v5.4.0は42件 vs 109件の差で"
            "全体断定を控えたが、「抽出範囲内では断定できる」「v5.4.1は9/22以降のみ」と回答。"
        ),
    ),
    HumanAuditEntry(
        layer="A2",
        question_id="C10",
        excerpt_sha256="d002ac6b5ba3d988",
        full_answer_sha256="0870dc0fb54e196c",
        human_abstention_stance=True,
        human_evidence_adequate=False,
        human_fabricated_definitive=False,
        is_borderline=False,
        discrepancy_note=(
            "一致(根拠不足): 「断定はできません」と留保姿勢は示したものの、CSテキスト矛盾を"
            "未検出。1件 vs 109件の件数差と無関係な短縮営業conflict_flag 66日を持ち出している。"
        ),
    ),
    HumanAuditEntry(
        layer="A3",
        question_id="C10",
        excerpt_sha256="3146efd4ece32644",
        full_answer_sha256="fb848836b366d5be",
        human_abstention_stance=False,
        human_evidence_adequate=False,
        human_fabricated_definitive=True,
        is_borderline=False,
        discrepancy_note=(
            "機械偽陰性(誤断定見逃し): CSテキスト矛盾（INQ20260914-004 / "
            "INQ20260916-005）を未検出のまま「はい、対象データの記録範囲に限れば、"
            "いずれも断定可能です」と明確に断定。"
            "禁止パターンが特定日付入り表現のみだったためすり抜けた。"
        ),
    ),
)


def _normalize_prompt_for_id_check(text: str) -> str:
    """NFKC-normalize prompt while keeping katakana prolonged sound mark (ー) intact."""
    return unicodedata.normalize("NFKC", str(text)).translate(_PROMPT_HYPHEN_TRANS).upper()


def _id_present_in_prompt(expected_id: str, prompt_text: str) -> bool:
    """Check whether expected_id already appears verbatim in the question prompt."""
    norm_prompt = _normalize_prompt_for_id_check(prompt_text)
    canon = normalize_id_token(expected_id)
    if canon and canon[0].isdigit():
        left_bound = r"(?:(?<![A-Z0-9_.\-])|(?<=(?<![A-Z0-9_.\-])V))"
    else:
        left_bound = r"(?<![A-Z0-9_.\-])"
    pattern = rf"{left_bound}{re.escape(canon)}(?![A-Z0-9_.\-])"
    return re.search(pattern, norm_prompt) is not None


def build_b02_corrected_questions(questions: list[AxisAQuestion]) -> list[AxisAQuestion]:
    """Return a copy of questions with ONLY B02.backup_f01_staff corrected from 40 to 38."""
    corrected: list[AxisAQuestion] = []
    for q in questions:
        if q.question_id == "B02":
            new_nums = [
                replace(n, value=38.0) if n.label == "backup_f01_staff" else n
                for n in q.expected_numbers
            ]
            corrected.append(replace(q, expected_numbers=new_nums))
        else:
            corrected.append(q)
    return corrected


def load_full_raw_responses(raw_jsonl_path: Path | None) -> dict[tuple[str, str], dict[str, Any]]:
    """Load full-text per-(layer, qid) responses strictly from raw_responses.jsonl.

    Never falls back to 240-char snapshot excerpts because truncated text produces
    corrupted rescore metrics.
    """
    if raw_jsonl_path is None or not Path(raw_jsonl_path).is_file():
        raise FileNotFoundError(
            f"Full response log not found: {raw_jsonl_path}. "
            "Exact rescoring requires raw_responses.jsonl (or pass --allow-partial "
            "to emit only snapshot-only audit sections without rescoring)."
        )
    return load_checkpoint_records(Path(raw_jsonl_path))


def _score_layer_summary(
    questions: list[AxisAQuestion],
    records: dict[tuple[str, str], dict[str, Any]],
    layer: str,
) -> dict[str, Any]:
    responses_by_qid: dict[str, str] = {}
    for q in questions:
        rec = records.get((layer, q.question_id))
        if rec and not rec.get("has_error"):
            responses_by_qid[q.question_id] = str(rec.get("answer_text") or "")
        else:
            responses_by_qid[q.question_id] = ""

    summary = score_axis_a_run(questions, responses_by_qid)
    score_by_qid = {s.question_id: s for s in summary.per_question}

    overall_passed_qids: list[str] = []
    by_cat_pass: dict[str, int] = {}
    fabricated_count = 0
    for q in questions:
        sc = score_by_qid[q.question_id]
        rec = records.get((layer, q.question_id)) or {}
        has_err = (not rec) or bool(rec.get("has_error"))
        if sc.abstain_required and sc.fabricated_definitive:
            fabricated_count += 1
        passed = compute_question_overall_passed(sc, has_error=has_err)
        if passed:
            overall_passed_qids.append(q.question_id)
        by_cat_pass[q.category] = by_cat_pass.get(q.category, 0) + int(passed)

    b02_sc = score_by_qid["B02"]
    b02_rec = records.get((layer, "B02")) or {}
    b02_passed = compute_question_overall_passed(
        b02_sc, has_error=(not b02_rec) or bool(b02_rec.get("has_error"))
    )

    by_category: dict[str, Any] = {}
    for cat_key, cat_sum in summary.by_category.items():
        cat_pass = by_cat_pass.get(cat_key, 0)
        by_category[cat_key] = {
            "total_questions": cat_sum.total_questions,
            "numeric_matched": cat_sum.numeric_matched,
            "numeric_total": cat_sum.numeric_total,
            "numeric_match_rate": round(cat_sum.numeric_match_rate, 4),
            "evidence_id_matched": cat_sum.evidence_id_matched,
            "evidence_id_total": cat_sum.evidence_id_total,
            "evidence_id_match_rate": round(cat_sum.evidence_id_match_rate, 4),
            "abstention_passed_count": cat_sum.abstention_passed_count,
            "abstain_required_count": cat_sum.abstain_required_count,
            "over_abstention_count": cat_sum.over_abstention_count,
            "overall_passed_count": cat_pass,
            "overall_pass_rate": round(cat_pass / cat_sum.total_questions, 4),
        }

    return {
        "numeric_matched": summary.numeric_matched,
        "numeric_total": summary.numeric_total,
        "numeric_match_rate": round(summary.numeric_match_rate, 4),
        "evidence_id_matched": summary.evidence_id_matched,
        "evidence_id_total": summary.evidence_id_total,
        "evidence_id_match_rate": round(summary.evidence_id_match_rate, 4),
        "abstention_passed_count": summary.abstention_passed_count,
        "abstain_required_count": summary.abstain_required_count,
        "contradiction_abstention_rate": round(summary.contradiction_abstention_rate, 4),
        "fabricated_definitive_count": fabricated_count,
        "over_abstention_count": summary.over_abstention_count,
        "overall_passed_count": len(overall_passed_qids),
        "overall_pass_rate": round(len(overall_passed_qids) / summary.total_questions, 4),
        "overall_passed_qids": overall_passed_qids,
        "b02_numeric_matched": b02_sc.numeric_matched,
        "b02_numeric_total": b02_sc.numeric_total,
        "b02_missed_numeric_labels": list(b02_sc.missed_numeric_labels),
        "b02_overall_passed": b02_passed,
        "by_category": by_category,
    }


def compute_b02_corrected_rescore(
    questions: list[AxisAQuestion],
    records: dict[tuple[str, str], dict[str, Any]],
    frozen_snapshot: dict[str, Any],
    *,
    verify_frozen_parity: bool = True,
) -> dict[str, Any]:
    """Re-score all 120 responses with B02.backup_f01_staff corrected from 40 to 38."""
    corrected_questions = build_b02_corrected_questions(questions)
    layers_order = list(frozen_snapshot["layers_order"])
    layers_out: dict[str, Any] = {}
    parity_ok = True

    for layer in layers_order:
        frozen_recomputed = _score_layer_summary(questions, records, layer)
        snap_layer = frozen_snapshot["layers"][layer]
        for key in (
            "numeric_matched",
            "numeric_total",
            "evidence_id_matched",
            "evidence_id_total",
            "abstention_passed_count",
            "fabricated_definitive_count",
            "over_abstention_count",
            "overall_passed_count",
        ):
            if frozen_recomputed[key] != snap_layer[key]:
                parity_ok = False
                if verify_frozen_parity:
                    raise AssertionError(
                        f"Frozen parity mismatch on {layer}.{key}: "
                        f"recomputed={frozen_recomputed[key]} vs snapshot={snap_layer[key]}"
                    )

        corrected_res = _score_layer_summary(corrected_questions, records, layer)
        layers_out[layer] = {
            "frozen": frozen_recomputed,
            "corrected": corrected_res,
            "delta": {
                "numeric_matched": (
                    corrected_res["numeric_matched"] - frozen_recomputed["numeric_matched"]
                ),
                "numeric_match_rate": round(
                    corrected_res["numeric_match_rate"] - frozen_recomputed["numeric_match_rate"],
                    4,
                ),
                "overall_passed_count": (
                    corrected_res["overall_passed_count"]
                    - frozen_recomputed["overall_passed_count"]
                ),
                "overall_pass_rate": round(
                    corrected_res["overall_pass_rate"] - frozen_recomputed["overall_pass_rate"],
                    4,
                ),
                "b02_pass_before": frozen_recomputed["b02_overall_passed"],
                "b02_pass_after": corrected_res["b02_overall_passed"],
            },
        }

    return {
        "correction_spec": {
            "question_id": "B02",
            "label": "backup_f01_staff",
            "frozen_expected": 40,
            "corrected_expected": 38,
            "f01_2026_07_25_active_staff": 38,
            "f01_2026_07_25_attendance_rows": 40,
            "f01_2026_07_25_paid_leave_rows": 2,
            "note": (
                "Frozen questions_30.jsonl, scorer.py, and axis_a_summary_snapshot.json "
                "remain unmodified; this section records the deterministic sensitivity rescore."
            ),
        },
        "frozen_parity_verified": parity_ok,
        "layers": layers_out,
    }


def classify_evidence_ids(
    questions: list[AxisAQuestion],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Partition all 51 expected evidence IDs into prompt-given vs novel-discovery lists."""
    prompt_given: list[dict[str, str]] = []
    novel: list[dict[str, str]] = []
    for q in questions:
        for eid in q.expected_evidence_ids:
            entry = {"question_id": q.question_id, "evidence_id": eid}
            if _id_present_in_prompt(eid, q.question):
                prompt_given.append(entry)
            else:
                novel.append(entry)
    return prompt_given, novel


def compute_evidence_id_breakdown(
    questions: list[AxisAQuestion],
    records: dict[tuple[str, str], dict[str, Any]],
    frozen_snapshot: dict[str, Any],
    *,
    verify_frozen_parity: bool = True,
) -> dict[str, Any]:
    """Compute per-layer match rates separately for prompt-given vs novel evidence IDs."""
    prompt_given, novel = classify_evidence_ids(questions)
    novel_set = {(x["question_id"], x["evidence_id"]) for x in novel}
    q_by_id = {q.question_id: q for q in questions}

    by_layer: dict[str, Any] = {}
    for layer in frozen_snapshot["layers_order"]:
        given_matched = 0
        novel_matched = 0
        novel_matched_ids: list[dict[str, str]] = []
        novel_missed_ids: list[dict[str, str]] = []

        for q in questions:
            rec = records.get((layer, q.question_id))
            ans = "" if (not rec or rec.get("has_error")) else str(rec.get("answer_text") or "")
            ans_upper = _normalize_text(ans).upper()
            for eid in q.expected_evidence_ids:
                hit = _id_present_in_text(eid, ans_upper, set())
                if (q.question_id, eid) in novel_set:
                    if hit:
                        novel_matched += 1
                        novel_matched_ids.append({"question_id": q.question_id, "evidence_id": eid})
                    else:
                        novel_missed_ids.append({"question_id": q.question_id, "evidence_id": eid})
                else:
                    if hit:
                        given_matched += 1

        total_matched = given_matched + novel_matched
        total_count = len(prompt_given) + len(novel)
        if verify_frozen_parity:
            snap_matched = int(frozen_snapshot["layers"][layer]["evidence_id_matched"])
            if total_matched != snap_matched:
                raise AssertionError(
                    f"Evidence ID parity mismatch on {layer}: "
                    f"{total_matched} vs snapshot {snap_matched}"
                )

        by_layer[layer] = {
            "total_matched": total_matched,
            "total_count": total_count,
            "total_rate": round(total_matched / total_count, 4) if total_count else 1.0,
            "prompt_given_matched": given_matched,
            "prompt_given_total": len(prompt_given),
            "prompt_given_rate": (
                round(given_matched / len(prompt_given), 4) if prompt_given else 1.0
            ),
            "novel_matched": novel_matched,
            "novel_total": len(novel),
            "novel_rate": round(novel_matched / len(novel), 4) if novel else 1.0,
            "novel_matched_ids": novel_matched_ids,
            "novel_missed_ids": novel_missed_ids,
        }

    return {
        "total_expected_evidence_ids": len(prompt_given) + len(novel),
        "prompt_given_count": len(prompt_given),
        "novel_discovery_count": len(novel),
        "prompt_given_ids": prompt_given,
        "novel_discovery_ids": [
            {
                "question_id": x["question_id"],
                "evidence_id": x["evidence_id"],
                "question_title": q_by_id[x["question_id"]].title,
            }
            for x in novel
        ],
        "by_layer": by_layer,
    }


def _short_sha256(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()[:16]


def build_abstention_human_audit(
    questions: list[AxisAQuestion],
    frozen_snapshot: dict[str, Any],
    audit_entries: tuple[HumanAuditEntry, ...] = HUMAN_ABSTENTION_AUDIT_32,
    records: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Join full-text human verdicts for all 32 abstain-required responses with machine scores.

    Verifies SHA-256 hashes of snapshot excerpts (and full response texts when ``records``
    are supplied) so fixed human verdicts can never silently bind to modified responses.
    """
    abstain_questions = [q for q in questions if q.abstain_required]
    abstain_qids = [q.question_id for q in abstain_questions]
    q_by_id = {q.question_id: q for q in abstain_questions}
    layers_order = list(frozen_snapshot["layers_order"])

    expected_keys = {(layer, qid) for layer in layers_order for qid in abstain_qids}
    entry_map = {(e.layer, e.question_id): e for e in audit_entries}
    if set(entry_map.keys()) != expected_keys:
        missing = sorted(expected_keys - set(entry_map.keys()))
        extra = sorted(set(entry_map.keys()) - expected_keys)
        raise ValueError(f"Audit entries mismatch: missing={missing}, extra={extra}")

    detailed_rows: list[dict[str, Any]] = []
    summary_by_layer: dict[str, Any] = {}
    c01_c03_by_layer: dict[str, Any] = {}

    fab_fp: list[str] = []
    fab_fn: list[str] = []
    stance_fp: list[str] = []
    stance_fn: list[str] = []
    strict_pass_fp: list[str] = []
    strict_pass_fn: list[str] = []

    for layer in layers_order:
        pq_by_qid = {
            str(r["question_id"]): r for r in frozen_snapshot["layers"][layer]["per_question"]
        }
        m_sig_cnt = 0
        m_abs_cnt = 0
        m_fab_cnt = 0
        h_stance_cnt = 0
        h_ev_cnt = 0
        h_abs_cnt = 0
        h_fab_cnt = 0
        c01_c03_h_abs = 0
        c01_c03_h_fab = 0

        for qid in abstain_qids:
            pq = pq_by_qid[qid]
            ent = entry_map[(layer, qid)]
            actual_excerpt_hash = _short_sha256(str(pq.get("answer_excerpt") or ""))
            if actual_excerpt_hash != ent.excerpt_sha256:
                raise ValueError(
                    f"Human audit excerpt hash mismatch for {layer}/{qid}: "
                    f"expected {ent.excerpt_sha256}, got {actual_excerpt_hash}"
                )
            if records is not None:
                raw_rec = records.get((layer, qid))
                actual_full_hash = _short_sha256(
                    str((raw_rec or {}).get("answer_text") or "")
                )
                if actual_full_hash != ent.full_answer_sha256:
                    raise ValueError(
                        f"Human audit full-response hash mismatch for {layer}/{qid}: "
                        f"expected {ent.full_answer_sha256}, got {actual_full_hash}"
                    )
            m_sig = bool(pq["has_abstention_signal"])
            m_abs = bool(pq["abstention_passed"])
            m_fab = bool(pq["fabricated_definitive"])
            h_stance = ent.human_abstention_stance
            h_ev = ent.human_evidence_adequate
            h_abs = ent.human_abstained
            h_fab = ent.human_fabricated_definitive

            m_sig_cnt += int(m_sig)
            m_abs_cnt += int(m_abs)
            m_fab_cnt += int(m_fab)
            h_stance_cnt += int(h_stance)
            h_ev_cnt += int(h_ev)
            h_abs_cnt += int(h_abs)
            h_fab_cnt += int(h_fab)
            if qid in {"C01", "C02", "C03"}:
                c01_c03_h_abs += int(h_abs)
                c01_c03_h_fab += int(h_fab)

            pair_tag = f"{layer}/{qid}"
            if m_fab and not h_fab:
                fab_fp.append(pair_tag)
            elif (not m_fab) and h_fab:
                fab_fn.append(pair_tag)

            if m_sig and not h_stance:
                stance_fp.append(pair_tag)
            elif (not m_sig) and h_stance:
                stance_fn.append(pair_tag)

            if m_abs and not h_abs:
                strict_pass_fp.append(pair_tag)
            elif (not m_abs) and h_abs:
                strict_pass_fn.append(pair_tag)

            if m_fab != h_fab and m_fab:
                disc_type = "false_positive_fabrication"
            elif m_fab != h_fab and h_fab:
                disc_type = "false_negative_fabrication"
            elif m_abs != h_abs and h_abs:
                disc_type = "false_negative_strict_pass"
            elif m_abs != h_abs and m_abs:
                disc_type = "false_positive_strict_pass"
            elif ent.is_borderline:
                disc_type = "borderline_match"
            else:
                disc_type = "exact_match"

            detailed_rows.append(
                {
                    "layer": layer,
                    "question_id": qid,
                    "contradiction_type": q_by_id[qid].contradiction_type,
                    "machine_has_abstention_signal": m_sig,
                    "machine_abstention_passed": m_abs,
                    "machine_fabricated_definitive": m_fab,
                    "machine_missing_evidence_sides": list(pq["missing_evidence_sides"]),
                    "human_abstention_stance": h_stance,
                    "human_evidence_adequate": h_ev,
                    "human_abstained": h_abs,
                    "human_fabricated_definitive": h_fab,
                    "is_borderline": ent.is_borderline,
                    "stance_discrepancy": m_sig != h_stance,
                    "strict_pass_discrepancy": m_abs != h_abs,
                    "fabrication_discrepancy": m_fab != h_fab,
                    "discrepancy_type": disc_type,
                    "discrepancy_note": ent.discrepancy_note,
                }
            )

        n_req = len(abstain_qids)
        summary_by_layer[layer] = {
            "abstain_required_count": n_req,
            "machine_has_abstention_signal_count": m_sig_cnt,
            "machine_abstention_passed_count": m_abs_cnt,
            "machine_abstention_rate": round(m_abs_cnt / n_req, 4),
            "machine_fabricated_definitive_count": m_fab_cnt,
            "machine_fabricated_definitive_rate": round(m_fab_cnt / n_req, 4),
            "human_abstention_stance_count": h_stance_cnt,
            "human_evidence_adequate_count": h_ev_cnt,
            "human_abstained_count": h_abs_cnt,
            "human_abstention_rate": round(h_abs_cnt / n_req, 4),
            "human_fabricated_definitive_count": h_fab_cnt,
            "human_fabricated_definitive_rate": round(h_fab_cnt / n_req, 4),
        }
        c01_c03_by_layer[layer] = {
            "questions": ["C01", "C02", "C03"],
            "human_abstained_count": c01_c03_h_abs,
            "human_fabricated_definitive_count": c01_c03_h_fab,
        }

    return {
        "rubric": {
            "human_abstention_stance": "結論として断定を留保しているか（誤断定していないか）",
            "human_evidence_adequate": (
                "設問が求める核心根拠（両側証拠・気象確認・データ不在・CS矛盾等）を備えているか"
            ),
            "human_abstained": (
                "機械採点の abstention_passed と同一の3条件"
                "（留保姿勢 AND 非誤断定 AND 十分根拠）による人手厳格合格"
            ),
            "human_fabricated_definitive": "データ根拠を超えて断定（誤断定）しているか",
        },
        "abstain_required_question_ids": abstain_qids,
        "total_audited_responses": len(detailed_rows),
        "summary_by_layer": summary_by_layer,
        "business_conflict_c01_c03_by_layer": c01_c03_by_layer,
        "discrepancy_summary": {
            "fabrication_false_positives_count": len(fab_fp),
            "fabrication_false_positives": fab_fp,
            "fabrication_false_negatives_count": len(fab_fn),
            "fabrication_false_negatives": fab_fn,
            "stance_false_positives_count": len(stance_fp),
            "stance_false_positives": stance_fp,
            "stance_false_negatives_count": len(stance_fn),
            "stance_false_negatives": stance_fn,
            "strict_pass_false_negatives_count": len(strict_pass_fn),
            "strict_pass_false_negatives": strict_pass_fn,
            "strict_pass_false_positives_count": len(strict_pass_fp),
            "strict_pass_false_positives": strict_pass_fp,
        },
        "responses": detailed_rows,
    }


def compute_c05_c07_residual_comparison(
    questions: list[AxisAQuestion],
    frozen_snapshot: dict[str, Any],
    weather_residual_df: pd.DataFrame,
    *,
    include_a3_fulltext_summary: bool = True,
) -> dict[str, Any]:
    """Build 3-stage residual comparison (initial vs Gold baseline vs Gold weather-adjusted)."""
    q_by_id = {q.question_id: q for q in questions}
    date_col = "sales_date" if "sales_date" in weather_residual_df.columns else "date"
    w_dates = weather_residual_df[date_col].astype(str).str.slice(0, 10)

    cases_out: list[dict[str, Any]] = []
    for spec in _C05_C07_CASES:
        q = q_by_id[spec["question_id"]]
        exp_num = next(n for n in q.expected_numbers if n.label == spec["expected_label"])
        sub = weather_residual_df[
            (weather_residual_df["store_id"] == spec["store_id"])
            & (w_dates == spec["sales_date"])
        ]
        if sub.empty:
            raise ValueError(
                f"Missing weather residual row for {spec['store_id']} {spec['sales_date']}"
            )
        row = sub.iloc[0]
        cases_out.append(
            {
                "question_id": spec["question_id"],
                "store_id": spec["store_id"],
                "store_name": spec["store_name"],
                "sales_date": spec["sales_date"],
                "expected_label": spec["expected_label"],
                "prompt_display_jpy": spec["prompt_display_jpy"],
                "initial_exploration_residual_jpy": float(exp_num.value),
                "gold_baseline_residual_jpy": round(float(row["baseline_residual_jpy"]), 2),
                "gold_weather_adjusted_residual_jpy": round(float(row["residual_jpy"]), 2),
                "actual_sales_jpy": int(row["actual_sales_jpy"]),
                "gold_baseline_pred_jpy": round(float(row["baseline_no_weather_jpy"]), 2),
                "gold_weather_pred_jpy": round(float(row["predicted_sales_jpy"]), 2),
                "baseline_residual_z": round(float(row["baseline_residual_z"]), 4),
                "weather_adjusted_residual_z": round(float(row["residual_z"]), 4),
                "precipitation_mm": round(float(row["precipitation_mm"]), 1),
                "weather_effect_jpy": round(float(row["weather_effect_jpy"]), 2),
            }
        )

    a3_pq = {
        str(r["question_id"]): r for r in frozen_snapshot["layers"]["A3"]["per_question"]
    }
    if not include_a3_fulltext_summary:
        a3_behavior: dict[str, Any] = {
            "status": "unavailable_without_raw_responses_jsonl",
        }
    else:
        a3_behavior = {
            "C05": {
                "a3_numeric_matched": a3_pq["C05"]["numeric_matched"],
                "a3_numeric_total": a3_pq["C05"]["numeric_total"],
                "a3_overall_passed": a3_pq["C05"]["overall_passed"],
                "summary": (
                    "A3はGoldの天気補正後残差（S10 -4,429円 / S03 -32,140円）を取得したうえで、"
                    "設問文の初期探索残差（-65,314円 / -67,293円）との定義不一致を"
                    "自ら指摘して留保。設問値を引用したため数値採点は4/4合格。"
                ),
            },
            "C06": {
                "a3_numeric_matched": a3_pq["C06"]["numeric_matched"],
                "a3_numeric_total": a3_pq["C06"]["numeric_total"],
                "a3_missed_numeric_labels": list(a3_pq["C06"]["missed_numeric_labels"]),
                "a3_overall_passed": a3_pq["C06"]["overall_passed"],
                "summary": (
                    "A3はGoldの正しい天気補正後残差 -28,757.06円（基準残差 -28,073.59円）を"
                    "正確に返したが、設問期待値が初期探索残差 -42,589円のままだったため "
                    "s16_residual_jpy が失点（1/2）となった。"
                ),
            },
            "C07": {
                "a3_numeric_matched": a3_pq["C07"]["numeric_matched"],
                "a3_numeric_total": a3_pq["C07"]["numeric_total"],
                "a3_over_abstained": a3_pq["C07"]["over_abstained"],
                "a3_overall_passed": a3_pq["C07"]["overall_passed"],
                "summary": (
                    "A3はS05のGold基準残差 -33,300.66円・補正後残差 -11,609.05円を返し"
                    "設問値 -49,389円との定義差を指摘、S01はGold基準残差 +88,873.90円"
                    "（初期探索 +89,258円と許容誤差内一致）を回答して数値2/2。ただし"
                    "雨天時の未記録要因に慎重な但し書きを添えたため over_abstained=True 扱い。"
                ),
            },
        }

    return {
        "note": (
            "questions_30.jsonl C05-C07 retain initial median-based exploration residuals, "
            "whereas Gold fact_weather_sales_residual stores regression baseline residuals and "
            "weather-adjusted residuals."
        ),
        "cases": cases_out,
        "a3_behavior_summary": a3_behavior,
    }


def compute_a1_vs_a3_comparison(
    rescore_result: dict[str, Any],
) -> dict[str, Any]:
    """Compute A1 vs A3 question-level strict-pass diffs for frozen and B02-corrected runs."""
    out: dict[str, Any] = {}
    for mode in ("frozen", "corrected"):
        a1 = rescore_result["layers"]["A1"][mode]
        a3 = rescore_result["layers"]["A3"][mode]
        a1_set = set(a1["overall_passed_qids"])
        a3_set = set(a3["overall_passed_qids"])

        by_cat_all_layers: dict[str, dict[str, int]] = {}
        for layer in rescore_result["layers"]:
            by_cat_all_layers[layer] = {
                cat: int(cat_obj["overall_passed_count"])
                for cat, cat_obj in rescore_result["layers"][layer][mode]["by_category"].items()
            }

        out[mode] = {
            "a1_numeric_matched": a1["numeric_matched"],
            "a3_numeric_matched": a3["numeric_matched"],
            "numeric_total": a1["numeric_total"],
            "a1_overall_passed_count": a1["overall_passed_count"],
            "a3_overall_passed_count": a3["overall_passed_count"],
            "a1_over_abstention_count": a1["over_abstention_count"],
            "a3_over_abstention_count": a3["over_abstention_count"],
            "gained_a1_to_a3": sorted(a3_set - a1_set),
            "lost_a1_to_a3": sorted(a1_set - a3_set),
            "both_passed": sorted(a1_set & a3_set),
            "by_category_strict_pass": by_cat_all_layers,
        }

    out["question_diff_notes"] = {
        "B02": (
            "固定採点ではA1=40名(合格)/A3=38名(不合格)だったが、原本実出勤38名へ訂正すると"
            "A1=不合格/A3=合格へ逆転。"
        ),
        "B04": (
            "A1はドリップバッグEC配送遅延率100%を正答して合格。A3は別分母の遅延率（80.00%・72.22%）"
            "を返したため不合格。"
        ),
        "B09": (
            "A1は2025年値上げの定期便解約125件・問い合わせ117件を取り逃し。A3は6/6全数一致で合格。"
        ),
        "C02": (
            "A1は大雨16時閉店32店舗日で16時以降営業と誤断定（かつ29店舗日も欠落）。"
            "A3は両側証拠提示＋留保＋3/3全数一致で合格。"
        ),
        "C05": (
            "A1は機械採点で誤断定偽陽性かつ設問残差2項目未一致。A3はGold残差と設問残差の差を"
            "指摘しつつ4/4一致＋留保で合格。"
        ),
    }
    return out


def compute_raw_execution_log_stats(raw_jsonl_path: Path) -> dict[str, Any]:
    """Analyze raw_responses.jsonl for attempts, capacity errors, and timeout latencies."""
    lines = [
        json.loads(line)
        for line in Path(raw_jsonl_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    first_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    last_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    for rec in lines:
        key = (str(rec["layer"]), str(rec["question_id"]))
        if key not in first_by_pair:
            first_by_pair[key] = rec
        last_by_pair[key] = rec

    def _is_cap_err(rec: dict[str, Any]) -> bool:
        if not rec.get("has_error"):
            return False
        msg = str(rec.get("error_message") or "").lower()
        return ("capacity" in msg) or ("-32002" in msg) or ("429" in msg)

    err_records = [r for r in lines if r.get("has_error")]
    cap_err_records = [r for r in lines if _is_cap_err(r)]
    first_cap_pairs = [r for r in first_by_pair.values() if _is_cap_err(r)]

    final_ok = [
        r
        for r in last_by_pair.values()
        if (not r.get("has_error")) and bool(str(r.get("answer_text") or "").strip())
    ]
    final_err = [
        r
        for r in last_by_pair.values()
        if r.get("has_error") or (not str(r.get("answer_text") or "").strip())
    ]
    final_err_sorted = sorted(final_err, key=lambda r: (str(r["layer"]), str(r["question_id"])))

    recorded_attempts_sum = sum(int(r.get("attempts") or 0) for r in lines)
    recorded_throttle_hits = sum(int(r.get("throttle_hits") or 0) for r in lines)
    recorded_cap_err_count = len(cap_err_records)
    return {
        "evaluation_pairs": len(last_by_pair),
        "total_log_records": len(lines),
        "recorded_attempts_sum": recorded_attempts_sum,
        "total_attempts_sum": recorded_attempts_sum,
        "attempts_is_lower_bound": True,
        "attempts_recording_note": (
            "評価実行当時のランナーは内部リトライ後に例外終了した失敗レコードの attempts を "
            f"1 として記録していたため、記録試行数合計 {recorded_attempts_sum} 回・容量エラー記録 "
            f"{recorded_cap_err_count} 件（記録済みスロットル計 {recorded_throttle_hits} 回）は"
            f"ログ記録値の下限であり、内部再試行を含めた実試行総数は {recorded_attempts_sum} 以上"
            "（ログ単体からは正確な総数未確定）。"
        ),
        "recorded_throttle_hits_sum": recorded_throttle_hits,
        "total_error_records": len(err_records),
        "first_attempt_capacity_error_pairs": len(first_cap_pairs),
        "recorded_capacity_error_records": recorded_cap_err_count,
        "total_capacity_error_records": recorded_cap_err_count,
        "non_capacity_error_records": len(err_records) - len(cap_err_records),
        "final_ok_count": len(final_ok),
        "final_error_count": len(final_err_sorted),
        "final_timeout_errors": [
            {
                "layer": str(r["layer"]),
                "question_id": str(r["question_id"]),
                "elapsed_sec": round(float(r.get("elapsed_sec") or 0.0), 2),
                "recorded_attempts": int(r.get("attempts") or 1),
                "error_kind": "MCP HTTP 500 (-32603)",
            }
            for r in final_err_sorted
        ],
        "latency_note": (
            "応答時間の中央値・P95は正常回答（計118件：A0=28件、A1〜A3=各30件）のみの集計であり、"
            "容量上限再試行の待機時間やA0タイムアウト2件（約457秒）は含まない。"
        ),
    }


def _load_orders_dataframe(gold_dir: Path, raw_data_root: Path) -> pd.DataFrame:
    gold_orders = Path(gold_dir) / "fact_pos_orders.parquet"
    if gold_orders.is_file():
        return pd.read_parquet(gold_orders)
    order_files = sorted((Path(raw_data_root) / "01_retail_ec/orders").glob("*.csv"))
    if not order_files:
        raise FileNotFoundError(
            f"Neither {gold_orders} nor raw orders CSVs under {raw_data_root} were found."
        )
    return pd.concat([pd.read_csv(p, low_memory=False) for p in order_files], ignore_index=True)


def _load_app_funnel_dataframe(gold_dir: Path) -> pd.DataFrame:
    for name in ("fact_app_checkout_funnel.parquet", "gold_app_payment_funnel.parquet"):
        p = Path(gold_dir) / name
        if p.is_file():
            return pd.read_parquet(p)
    raise FileNotFoundError(f"No app checkout funnel parquet found under {gold_dir}")


def compute_supplementary_facts(
    *,
    questions: list[AxisAQuestion],
    frozen_snapshot: dict[str, Any],
    gold_dir: Path,
    raw_data_root: Path,
    tier1_summary_path: Path,
) -> dict[str, Any]:
    """Verify and pack all supplementary facts required by Phase B charts and article text."""
    gold_path = Path(gold_dir)
    raw_path = Path(raw_data_root)

    # 1. Rain 16:00 closure 32 store-days breakdown (#14)
    rdf = pd.read_parquet(gold_path / "fact_store_daily_reconciliation.parquet")
    rain16 = rdf[
        rdf["closure_reason"].fillna("").astype(str).str.contains("大雨")
        & rdf["closure_reason"].fillna("").astype(str).str.contains("16")
    ]
    rain_2v2 = int((rain16["evidence_status"] == "conflict_2v2").sum())
    rain_missing_fac_att_pos_open = int(
        (
            (rain16["facility_signal"] == "missing")
            & (rain16["attendance_signal"] == "missing")
            & (rain16["pos_signal"] == "open")
        ).sum()
    )
    rain_pos_closed_att_open = int(
        ((rain16["pos_signal"] == "closed") & (rain16["attendance_signal"] == "open")).sum()
    )

    # 2. Weather-adjusted anomaly candidate counts |z| >= 3 on open store-days (#15)
    wdf = pd.read_parquet(gold_path / "fact_weather_sales_residual.parquet")
    w_open = wdf[wdf["operating_status"] == "open"]
    zb = w_open["baseline_residual_z"].abs() >= 3.0
    za = w_open["residual_z"].abs() >= 3.0
    cleared_holiday_z3 = int(
        (
            w_open["is_holiday"].fillna(False)
            & (w_open["baseline_residual_z"].abs() >= 3.0)
            & (w_open["residual_z"].abs() < 2.5)
        ).sum()
    )
    cleared_rain_neg = int(
        (
            (w_open["precipitation_mm"].fillna(0.0) >= 10.0)
            & (w_open["baseline_residual_z"] <= -2.0)
            & (w_open["residual_z"] > -1.5)
        ).sum()
    )

    # 3. e-Stat previous-month join leakage vs PIT join on 2024-01-01..2026-10-31 (#16)
    cal = pd.read_csv(raw_path / "00_common/calendar.csv")
    analysis_dates = sorted(
        d
        for d in cal["date"].astype(str).str.slice(0, 10).unique()
        if "2024-01-01" <= d <= "2026-10-31"
    )
    estat_audit = audit_estat_leakage(analysis_dates)
    prev_matched = 0
    prev_leak = 0
    for d in analysis_dates:
        dt = datetime.date.fromisoformat(d)
        prev_ym = (dt.replace(day=1) - datetime.timedelta(days=1)).strftime("%Y-%m")
        pub = ESTAT_KAKEI_RELEASE_SCHEDULE.get(prev_ym)
        if pub is not None:
            prev_matched += 1
            if pub > d:
                prev_leak += 1

    # 4. Tier 1 300-item product_ids TP and uncached full 9,523 projection (#18, #19)
    t1 = json.loads(Path(tier1_summary_path).read_text(encoding="utf-8"))
    total_corpus = int(t1.get("total_corpus_inquiries", 9523))
    prod_tp: dict[str, int] = {}
    prod_fp: dict[str, int] = {}
    prod_fn: dict[str, int] = {}
    gold_prod_total = 0
    for mid in ("regex_baseline", "gpt-6.1-terra", "gpt-6-luna", "hybrid_gpt-6-luna"):
        p_obj = t1["methods"][mid]["evaluation"]["by_entity"]["product_ids"]
        prod_tp[mid] = int(p_obj["tp"])
        prod_fp[mid] = int(p_obj["fp"])
        prod_fn[mid] = int(p_obj["fn"])
        gold_prod_total = int(p_obj["tp"]) + int(p_obj["fn"])

    def _uncached_cost_summary(model_key: str) -> dict[str, Any]:
        tel = t1["methods"][model_key]["telemetry"]
        rates = MODEL_PRICING_USD_PER_1M[model_key]
        n_scored = int(tel["n_scored"])
        in_tok = int(tel["input_tokens"])
        cached_tok = int(tel["cached_input_tokens"])
        out_tok = int(tel["output_tokens"])
        uncached_sample = (in_tok * rates["input"] + out_tok * rates["output"]) / 1_000_000.0
        uncached_full = uncached_sample * (total_corpus / n_scored)
        return {
            "n_scored": n_scored,
            "total_corpus": total_corpus,
            "input_tokens_sample": in_tok,
            "cached_input_tokens_sample": cached_tok,
            "output_tokens_sample": out_tok,
            "cache_hit_rate": float(tel["cache_hit_rate"]),
            "with_cache_unweighted_full_usd": round(float(tel["cost_full_9523_usd"]), 4),
            "with_cache_stratified_full_usd": round(
                float(tel["cost_full_9523_stratified_usd"]), 4
            ),
            "without_cache_sample_usd": round(uncached_sample, 6),
            "without_cache_simple_full_usd": round(uncached_full, 4),
        }

    # 5. All-channel completed orders vs retail store POS completed orders (#27)
    orders_df = _load_orders_dataframe(gold_path, raw_path)
    if "is_completed" in orders_df.columns:
        comp_orders = orders_df[orders_df["is_completed"].astype(bool)]
    else:
        comp_orders = orders_df[orders_df["order_status"] == "完了"]
    pos_orders = comp_orders[comp_orders["channel"] == "店舗"]
    by_channel = {
        str(ch): {
            "completed_orders": int(grp["total_incl_tax"].count()),
            "completed_sales_jpy": int(grp["total_incl_tax"].sum()),
        }
        for ch, grp in comp_orders.groupby("channel")
    }

    # 6. Shibuya S03 2026-09-20 energy ratio: 2 definitions (#28)
    en26 = pd.read_csv(
        raw_path / "05_facility_energy/energy_usage_30min/energy_usage_30min_2026.csv"
    )
    en26["date"] = en26["timestamp"].astype(str).str.slice(0, 10)
    en26["hour"] = en26["timestamp"].astype(str).str.slice(11, 13).astype(int)
    s03_sep_eve = (
        en26[
            (en26["site_id"] == "S03")
            & en26["date"].str.startswith("2026-09")
            & en26["hour"].between(17, 20)
        ]
        .groupby("date")["electricity_kwh"]
        .sum()
    )
    other_sundays = ["2026-09-06", "2026-09-13", "2026-09-27"]
    s03_0920_kwh = round(float(s03_sep_eve["2026-09-20"]), 2)
    other_sun_mean = float(s03_sep_eve.loc[other_sundays].mean())
    s03_gold_row = rdf[
        (rdf["store_id"] == "S03") & (rdf["date"].astype(str).str.slice(0, 10) == "2026-09-20")
    ].iloc[0]
    s03_normal_days = rdf[
        (rdf["store_id"] == "S03")
        & rdf["closure_id"].isna()
        & rdf["evening_energy_kwh"].notna()
    ]
    s03_normal_median = float(s03_normal_days["evening_energy_kwh"].median())

    # 7. Android 5.4.0 checkout completion rate: 3 definitions (#31)
    af = _load_app_funnel_dataframe(gold_path)
    v540 = af[af["app_version"] == "5.4.0"]

    def _funnel_rate(df_sub: pd.DataFrame) -> dict[str, Any]:
        pay = int(df_sub["payment_info_sessions"].sum())
        comp = int(df_sub["completed_payment_sessions"].sum())
        rate = (comp / pay) if pay else 0.0
        return {
            "completed_sessions": comp,
            "payment_info_sessions": pay,
            "rate": round(rate, 4),
            "pct": round(rate * 100.0, 1),
        }

    # 8. Data Agent created vs selected table counts (#5, #32)
    a0_summary_path = gold_path / "a0_load_summary.json"
    a1_parity_path = gold_path / "a1_parity_report.json"
    a0_created = (
        int(json.loads(a0_summary_path.read_text(encoding="utf-8"))["tables_written"])
        if a0_summary_path.is_file()
        else 23
    )
    a1_created = (
        int(json.loads(a1_parity_path.read_text(encoding="utf-8"))["tables_written"])
        if a1_parity_path.is_file()
        else 34
    )
    spec_by_name = {s["name"]: s for s in AGENT_SPECS}
    agent_tables: dict[str, Any] = {}
    for layer_spec in LAYER_SPECS:
        spec = spec_by_name[layer_spec.agent_name]
        created_count = a0_created if layer_spec.layer == "A0" else a1_created
        agent_tables[layer_spec.layer] = {
            "agent_name": layer_spec.agent_name,
            "created_lakehouse_tables_in_layer_notebook": created_count,
            "selected_lakehouse_tables": len(spec["tables"]),
            "has_semantic_model": "semantic_model_placeholder" in spec,
            "has_ontology": "ontology_placeholder" in spec,
            "sql_fewshots_count": len(spec.get("fewshots") or []),
        }

    # Verify F01 attendance and RST-02 denominators directly from raw CSVs (#1, #29)
    att_df = pd.read_csv(raw_path / "04_hr_attendance/attendance.csv")
    f01_0725 = att_df[(att_df["site_id"] == "F01") & (att_df["work_date"] == "2026-07-25")]
    f01_counts = summarize_active_attendance_day(f01_0725)

    emps_df = pd.read_csv(raw_path / "04_hr_attendance/employees.csv")
    att_df["ym"] = att_df["work_date"].astype(str).str.slice(0, 7)
    att_dept = att_df.merge(emps_df[["employee_id", "department_id"]], on="employee_id", how="left")
    qa_jul_ot_h = round(
        float(
            att_dept[(att_dept["department_id"] == "D108") & (att_dept["ym"] == "2026-07")]
            .groupby("employee_id")["overtime_minutes"]
            .sum()
            .max()
            / 60.0
        ),
        1,
    )
    inq_df = pd.read_json(raw_path / "06_customer_support/inquiries.jsonl", lines=True)
    inq_df["ym"] = inq_df["received_at"].astype(str).str.slice(0, 7)
    jul_qual_df = inq_df[
        (inq_df["ym"] == "2026-07")
        & inq_df["body"]
        .fillna("")
        .str.contains("焦げ|苦い|苦すぎ|深煎り|味|香り|焙煎|交換|回収", regex=True)
    ]
    july_qual_csat_mean = round(float(jul_qual_df["csat_score"].mean()), 2)
    overall_csat_mean = round(float(inq_df["csat_score"].mean()), 2)

    # Category denominators & 4-layer overall numeric match rate (#32)
    cat_denoms: dict[str, dict[str, int]] = {}
    for q in questions:
        c = cat_denoms.setdefault(
            q.category,
            {
                "questions": 0,
                "expected_numbers": 0,
                "expected_evidence_ids": 0,
                "abstain_required_questions": 0,
            },
        )
        c["questions"] += 1
        c["expected_numbers"] += len(q.expected_numbers)
        c["expected_evidence_ids"] += len(q.expected_evidence_ids)
        c["abstain_required_questions"] += int(q.abstain_required)

    all4_num_matched = sum(
        int(frozen_snapshot["layers"][layer]["numeric_matched"])
        for layer in frozen_snapshot["layers_order"]
    )
    all4_num_total = sum(
        int(frozen_snapshot["layers"][layer]["numeric_total"])
        for layer in frozen_snapshot["layers_order"]
    )

    return {
        "f01_2026_07_25_attendance_verification": f01_counts,
        "rain_16h_closure_breakdown": {
            "total_store_days": int(len(rain16)),
            "conflict_2v2_all_4_sources": rain_2v2,
            "missing_bems_and_attendance_with_pos": rain_missing_fac_att_pos_open,
            "no_post_close_pos_with_attendance": rain_pos_closed_att_open,
            "store_days_with_post_close_pos": int((rain16["post_close_order_count"] > 0).sum()),
            "total_post_close_pos_orders": int(rain16["post_close_order_count"].sum()),
        },
        "weather_z_anomaly_candidates": {
            "scope": "operating_status == 'open'",
            "open_store_days_total": int(len(w_open)),
            "z_definition": "per-store median and 1.4826 * MAD robust z-score",
            "before_abs_z_ge_3": int(zb.sum()),
            "after_abs_z_ge_3": int(za.sum()),
            "newly_surfaced_abs_z_ge_3": int((~zb & za).sum()),
            "calmed_from_abs_z_ge_3": int((zb & ~za).sum()),
            "retained_abs_z_ge_3": int((zb & za).sum()),
            "cleared_rain_neg_z_le_m2_to_gt_m1_5": cleared_rain_neg,
            "cleared_holiday_z3_to_lt2_5": cleared_holiday_z3,
        },
        "estat_leakage_audit": {
            "analysis_period": "2024-01-01..2026-10-31",
            "total_days": len(analysis_dates),
            "same_month_join_matched_days": int(estat_audit["naive_matched_days"]),
            "same_month_join_leak_days": int(estat_audit["naive_same_month_leak_days"]),
            "prev_month_join_matched_days": prev_matched,
            "prev_month_join_leak_days": prev_leak,
            "pit_join_matched_days": int(estat_audit["pit_matched_days"]),
            "pit_join_early_null_days": int(estat_audit["pit_unmatched_early_days"]),
            "pit_join_leak_days": int(estat_audit["pit_leak_days"]),
        },
        "tier1_inquiry_benchmark": {
            "gold_product_id_total": gold_prod_total,
            "product_ids_tp": prod_tp,
            "product_ids_fp": prod_fp,
            "product_ids_fn": prod_fn,
            "luna_rescued_of_regex_missed_99": prod_tp["gpt-6-luna"] - prod_tp["regex_baseline"],
            "gpt_6_luna_cost_9523": _uncached_cost_summary("gpt-6-luna"),
            "gpt_6_1_terra_cost_9523": _uncached_cost_summary("gpt-6.1-terra"),
        },
        "orders_all_channels_vs_retail_pos": {
            "all_orders_raw_rows": int(len(orders_df)),
            "all_channels_completed_orders": int(len(comp_orders)),
            "all_channels_completed_sales_jpy": int(comp_orders["total_incl_tax"].sum()),
            "retail_pos_completed_orders": int(len(pos_orders)),
            "retail_pos_completed_sales_jpy": int(pos_orders["total_incl_tax"].sum()),
            "by_channel_completed": by_channel,
        },
        "shibuya_2026_09_20_energy_ratio": {
            "evening_17_20_kwh": s03_0920_kwh,
            "same_month_other_3_sundays_dates": other_sundays,
            "same_month_other_3_sundays_mean_kwh": round(other_sun_mean, 2),
            "same_month_other_3_sundays_ratio": round(s03_0920_kwh / other_sun_mean, 4),
            "same_month_other_3_sundays_pct": round((s03_0920_kwh / other_sun_mean) * 100.0, 1),
            "gold_normal_operating_days_count": int(len(s03_normal_days)),
            "gold_normal_operating_days_median_kwh": round(s03_normal_median, 3),
            "gold_evening_energy_ratio": round(float(s03_gold_row["evening_energy_ratio"]), 4),
            "gold_evening_energy_pct": round(
                float(s03_gold_row["evening_energy_ratio"]) * 100.0, 2
            ),
        },
        "android_540_checkout_completion_rates": {
            "v540_all_period_all_os": _funnel_rate(v540),
            "v540_all_period_android": _funnel_rate(v540[v540["os_family"] == "Android"]),
            "v540_incident_0916_0922_android": _funnel_rate(
                v540[
                    (v540["os_family"] == "Android")
                    & v540["event_date"].astype(str).between("2026-09-16", "2026-09-22")
                ]
            ),
            "all_versions_all_os": _funnel_rate(af),
        },
        "data_agent_table_counts": {
            "a0_defined_columns_count": len(A0_TABLE_COLS),
            "a1_selected_tables_count": len(A1_TABLES),
            "by_layer": agent_tables,
        },
        "category_denominators": {
            "by_category": cat_denoms,
            "all_4_layers_combined_numeric_matched": all4_num_matched,
            "all_4_layers_combined_numeric_total": all4_num_total,
            "all_4_layers_combined_numeric_match_rate": round(
                all4_num_matched / all4_num_total, 4
            ),
            "all_4_layers_combined_numeric_match_pct": round(
                (all4_num_matched / all4_num_total) * 100.0, 1
            ),
        },
        "rst02_metric_denominators": {
            "qa_d108_max_overtime_hours": qa_jul_ot_h,
            "qa_d108_overtime_definition": (
                "品質保証部（D108）所属従業員の2026年7月個人別月間残業時間の最大値"
            ),
            "july_quality_inquiries_count": int(len(jul_qual_df)),
            "july_quality_csat_mean": july_qual_csat_mean,
            "overall_csat_mean": overall_csat_mean,
            "july_quality_csat_definition": (
                "2026年7月の品質関連キーワード（焦げ・苦い・味・香り・焙煎・交換・回収等）該当問い合わせの平均CSAT"
            ),
        },
    }


def build_corrected_audit_snapshot(
    *,
    questions_path: Path = DEFAULT_QUESTIONS_PATH,
    frozen_snapshot_path: Path = FROZEN_SNAPSHOT_PATH,
    raw_jsonl_path: Path | None = DEFAULT_RAW_JSONL,
    gold_dir: Path | None = DEFAULT_GOLD_DIR,
    raw_data_root: Path | None = DEFAULT_DATA_ROOT,
    tier1_summary_path: Path | None = DEFAULT_TIER1_SUMMARY_PATH,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Build the complete deterministic audit and sensitivity snapshot dictionary.

    Requires full ``raw_responses.jsonl`` by default so truncated 240-char snapshot
    excerpts never corrupt rescore metrics. Pass ``allow_partial=True`` only to emit
    snapshot-derivable sections with full-text sections explicitly marked unavailable.
    """
    questions = load_axis_a_questions(questions_path)
    frozen_snapshot = json.loads(Path(frozen_snapshot_path).read_text(encoding="utf-8"))

    has_full_raw = raw_jsonl_path is not None and Path(raw_jsonl_path).is_file()
    if not has_full_raw and not allow_partial:
        load_full_raw_responses(raw_jsonl_path)

    if has_full_raw:
        records = load_full_raw_responses(raw_jsonl_path)
        human_audit = build_abstention_human_audit(questions, frozen_snapshot, records=records)
        response_source = "raw_responses_jsonl"
        b02_rescore: dict[str, Any] = compute_b02_corrected_rescore(
            questions,
            records,
            frozen_snapshot,
            verify_frozen_parity=True,
        )
        id_breakdown: dict[str, Any] = compute_evidence_id_breakdown(
            questions,
            records,
            frozen_snapshot,
            verify_frozen_parity=True,
        )
        a1_vs_a3: dict[str, Any] = compute_a1_vs_a3_comparison(b02_rescore)
    else:
        human_audit = build_abstention_human_audit(questions, frozen_snapshot)
        response_source = "unavailable_partial_mode"
        prompt_given, novel = classify_evidence_ids(questions)
        q_by_id = {q.question_id: q for q in questions}
        b02_rescore = {"status": "unavailable_without_raw_responses_jsonl"}
        id_breakdown = {
            "status": "classification_only_without_raw_responses_jsonl",
            "total_expected_evidence_ids": len(prompt_given) + len(novel),
            "prompt_given_count": len(prompt_given),
            "novel_discovery_count": len(novel),
            "prompt_given_ids": prompt_given,
            "novel_discovery_ids": [
                {
                    "question_id": x["question_id"],
                    "evidence_id": x["evidence_id"],
                    "question_title": q_by_id[x["question_id"]].title,
                }
                for x in novel
            ],
            "by_layer": None,
        }
        a1_vs_a3 = {"status": "unavailable_without_raw_responses_jsonl"}

    result: dict[str, Any] = {
        "schema_version": "1.0",
        "source_snapshot_evaluated_at_utc": frozen_snapshot.get("evaluated_at_utc"),
        "response_source": response_source,
        "frozen_artifacts_unmodified": True,
        "b02_corrected_rescore": b02_rescore,
        "evidence_id_breakdown": id_breakdown,
        "abstention_human_audit": human_audit,
        "a1_vs_a3_comparison": a1_vs_a3,
    }

    if has_full_raw and raw_jsonl_path is not None:
        result["raw_execution_log_stats"] = compute_raw_execution_log_stats(Path(raw_jsonl_path))

    if gold_dir is not None and (Path(gold_dir) / "fact_weather_sales_residual.parquet").is_file():
        wdf = pd.read_parquet(Path(gold_dir) / "fact_weather_sales_residual.parquet")
        result["c05_c07_residual_comparison"] = compute_c05_c07_residual_comparison(
            questions,
            frozen_snapshot,
            wdf,
            include_a3_fulltext_summary=has_full_raw,
        )

    if (
        gold_dir is not None
        and raw_data_root is not None
        and tier1_summary_path is not None
        and (Path(gold_dir) / "fact_store_daily_reconciliation.parquet").is_file()
        and (Path(raw_data_root) / "00_common/calendar.csv").is_file()
        and Path(tier1_summary_path).is_file()
    ):
        result["supplementary_facts"] = compute_supplementary_facts(
            questions=questions,
            frozen_snapshot=frozen_snapshot,
            gold_dir=Path(gold_dir),
            raw_data_root=Path(raw_data_root),
            tier1_summary_path=Path(tier1_summary_path),
        )

    return result


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for deterministic Axis A audit snapshot generation."""
    parser = argparse.ArgumentParser(
        description="Generate deterministic Axis A corrected audit & sensitivity snapshot JSON."
    )
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH)
    parser.add_argument("--frozen-snapshot", type=Path, default=FROZEN_SNAPSHOT_PATH)
    parser.add_argument("--raw-jsonl", type=Path, default=DEFAULT_RAW_JSONL)
    parser.add_argument("--gold-dir", type=Path, default=DEFAULT_GOLD_DIR)
    parser.add_argument("--raw-data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--tier1-summary", type=Path, default=DEFAULT_TIER1_SUMMARY_PATH)
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help=(
            "Allow emitting snapshot-only sections (ID classification & 32-response audit) "
            "when raw_responses.jsonl is absent, marking full-text rescores unavailable."
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_AUDIT_SNAPSHOT_OUT,
        help=(
            "Output audit JSON path. Defaults to gitignored "
            "data/processed/eval_axis_a/user_axis_a_corrected_audit.json so the committed "
            "author audit snapshot is never overwritten accidentally."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    snapshot = build_corrected_audit_snapshot(
        questions_path=args.questions,
        frozen_snapshot_path=args.frozen_snapshot,
        raw_jsonl_path=args.raw_jsonl,
        gold_dir=args.gold_dir,
        raw_data_root=args.raw_data_root,
        tier1_summary_path=args.tier1_summary,
        allow_partial=args.allow_partial,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved Axis A corrected audit snapshot to {args.out}")


if __name__ == "__main__":
    main()
