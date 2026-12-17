# fabric-zenn-2026-public

- **公開記事（Zenn）**: [生データ〜Ontology ４段階で精度はどう変わる？Fabric Data Agent で試してみた](https://zenn.dev/microsoft/articles/f4ca05a29434d5)
- **対象コンテスト**: [Zenn × Microsoft Fabric 記事投稿コンテスト 2026](https://zenn.dev/contests/microsoft-fabric-2026)

Zenn × Microsoft Fabric 記事投稿コンテスト 2026 向けの再現コード・Fabric アイテム定義（Lakehouse / Notebooks / 評価用・レポート用分離 Direct Lake Semantic Model / Fabric IQ Ontology / Fabric Data Agent / Power BI PBIR / `fabric-cicd`）・評価ハーネス一式です。

> **位置づけ・データ境界の明記**: 本リポジトリは Microsoft 社員による個人検証の成果物です。公式配布ダミーデータ（Contoso Coffee）・公開オープンデータ（気象庁・e-Stat）と、本検証で自作した正規化・評価・再現スクリプトの境界を明確に分離しています。

## 実行前の注意事項（必読）

- **専用の空ワークスペースを推奨**: 既存ワークスペースとの混在を避けるため、空の Fabric ワークスペースを用意して展開してください。`.env` に `FABRIC_REPRO_WORKSPACE_ID` を記入しておけば、各展開スクリプトで `--use-repro-workspace` を指定して安全に再現用ワークスペースへ切り替えられます（その場合 `FABRIC_LAKEHOUSE_ID` も同ワークスペース内の Lakehouse GUID に合わせてください）。
- **同名 Delta テーブルの上書きに注意**: `nb_00_load_bronze_a0` および `nb_01_build_gold_a1` は `mode("overwrite")`・`overwriteSchema=true` で Lakehouse の Managed Delta テーブルを書き込みます。既存テーブルと同名の場合は上書きされます。
- **前提ツール・認証・権限（Tier 1 / Tier 2）**:
  - Azure CLI（`az`）をインストールし、事前に `az login` で対象テナントへサインイン済みであること。
  - **Fabric 権限・テナント設定**: 対象ワークスペースの Contributor 以上。Tier 2 の Data Agent・AI Functions・Ontology 連携を利用するには有償 Fabric Capacity（F2 以上）およびテナント設定（Copilot / Azure OpenAI / Data Agent / Cross-geo AI 等）の有効化が必要です。
  - **Microsoft Foundry RBAC（Tier 1・Tier 2 カスタム AI Functions）**: 対象 Foundry リソースに対する Entra ID キーレス推論権限（例: Cognitive Services OpenAI User 等）が必要です。
- **インターネット接続要件**: Contoso Coffee 原本取得（GitHub）、気象庁の過去観測データ取得（`www.data.jma.go.jp`）、PyPI 依存取得、Azure / Fabric API 呼出のためインターネット接続が必要です（取得済み気象 HTML キャッシュを再利用する場合は `--offline` / `--offline-jma` を指定できます）。
- **課金および Capacity `Pause` 時の注意**: 検証終了後に Fabric Capacity を `Pause`（`scripts.fabric.capacity_ops pause` または Azure ポータル）するとコンピュート課金を止められますが、[Microsoft 公式仕様（Pause and resume your capacity）](https://learn.microsoft.com/en-us/fabric/enterprise/pause-resume) のとおり、停止時点に残存している平滑化処理（smoothing）や超過分（overage）は停止時に精算・課金され得ます。また、OneLake ストレージ料金および Microsoft Foundry のモデル利用料は Fabric Capacity とは別に課金されます。

## 再現ティア（Tier 0〜Tier 2）

| Tier | 必要な環境 | 再現できる範囲 |
|---|---|---|
| **Tier 0** | ローカル Python または Fabric 試用版のみ（有償容量不要） | Contoso Coffee 取得・営業時間矛盾検証・Excel 8 書式正規化・気象庁全 14 観測所結合＆天気補正売上残差・e-Stat point-in-time 公表日監査・正規表現 `text_entity_link`・`local_parity_baseline.json` 生成・記事用図版 7 枚再生成・`nb_00_load_bronze_a0` / `nb_01_build_gold_a1`・Direct Lake Semantic Model（評価用 16 表 `sm_contoso_coffee_eval`） |
| **Tier 1** | Tier 0 ＋ 自前 Microsoft Foundry モデル（Azure） | 問い合わせ 300 件ゴールドに対する Microsoft Foundry（`gpt-6.1-terra` / `gpt-6-luna`）直接呼出ベンチマーク（Entra ID キーレス認証・`store=false`） |
| **Tier 2** | 有償 Fabric Capacity（F2 以上） | Fabric IQ Ontology（`ont_spike_g0` / `ont_contoso_coffee`）・Fabric Data Agent（`da_contoso_a0`〜`a3`）・30 問 × 4 段階（120 評価ケース）自動評価・レポート用 17 表 Semantic Model（`sm_contoso_coffee`）＆ Power BI PBIR 3 ページ・任意の Fabric AI Functions（`nb_02_ai_functions_300`）・`fabric-cicd` 展開 |

*Microsoft Learn 公式ドキュメント確認基準日: `2026-12-17`*

- [Fabric trial capacity](https://learn.microsoft.com/en-us/fabric/fundamentals/fabric-trial)
- [Fabric features by SKU](https://learn.microsoft.com/en-us/fabric/enterprise/fabric-features)
- [Pause and resume your capacity](https://learn.microsoft.com/en-us/fabric/enterprise/pause-resume)
- [AI Functions overview](https://learn.microsoft.com/en-us/fabric/data-science/ai-functions/overview)
- [Fabric data agent concepts](https://learn.microsoft.com/en-us/fabric/data-science/concept-data-agent)
- [fabric-cicd parameterization](https://microsoft.github.io/fabric-cicd/latest/how_to/parameterization/)

## 動作環境・実測バージョン

- **対応 Python**: `>=3.11,<3.14`（推奨 Python 3.13、Microsoft Fabric Spark Runtime 2.0 既定準拠）および [`uv`](https://docs.astral.sh/uv/)
- **直接依存（`pyproject.toml`）**: `numpy>=1.26.0`, `openpyxl>=3.1.5`, `pandas>=2.2.0,<3.0.0`, `pyarrow>=18.0.0`
- **実測時の主要ライブラリバージョン（参考）**: Python `3.13.18` / `pandas 2.3.3` / `pyarrow 26.0.1` / `numpy 2.5.5` / `openpyxl 3.1.5`

## Tier 0：ローカル完結クイックスタート（クラウド不要）

```bash
# 1. 依存関係の同期
uv sync

# 2. 単体テスト・Lint・Tier 0 互換性静的検証
uv run pytest
uv run ruff check .
uv run python -m scripts.fabric.verify_tier0_compat

# 3. Contoso Coffee 取得・一次探索・Gold Parquet 10 本の一括生成
#    ※ 気象・残差は OneLake 転送先と同じ data/processed/gold/ へ出力
uv run python -m scripts.contoso.explore
uv run python scripts/pipeline/__init__.py
uv run python -m scripts.external.jma_fetcher \
  --output-parquet data/processed/gold/jma_daily_observations.parquet
uv run python -m scripts.pipeline.weather_residual \
  --jma-parquet data/processed/gold/jma_daily_observations.parquet \
  --output-parquet data/processed/gold/fact_weather_sales_residual.parquet
uv run python -m scripts.nlp.text_entity_link

# 4. パリティ検証基準値 JSON のローカル生成（任意・クラウド不要で確認可能）
uv run python -m scripts.fabric.upload_to_onelake --generate-baseline \
  --raw-data-root data/raw/contoso-coffee-dummy-data/contoso-coffee-dummy-data/data
```

### 記事用図版 7 枚の再生成とスクリーンショットの扱い

記事用図版 7 枚（構成図 `fig00`＋データ可視化 `fig01`〜`fig06`）は配布済みスナップショットからローカル再生成できます（HTML/SVG の PNG ラスタライズにローカルの Google Chrome または Microsoft Edge を使用します。`fig00` 内の公式 Microsoft Fabric / Azure アイコン原本 SVG は再配布を避けるため未収録で、任意で `FABRIC_ARCH_ICONS_DIR` へ配置すると反映されます）:

```bash
uv run python -m scripts.charts.render_article1_images --only charts
# （`--figs-only` でも同等に fig00..fig06 のみを出力します）
```

> **ポータル画面スクリーンショット（`slot01`〜`slot05`）について**: `articles/article-1/images/` に収録しているポータル画面 5 枚は、機微情報をマスキング済みの配布画像のみです。マスキング前の元キャプチャはプライバシー保護のため公開リポジトリには含めていません。

## Tier 1：Microsoft Foundry 問い合わせ 300 件ベンチマーク

1. `.env.example` を `.env` にコピーし、`FOUNDRY_OPENAI_ENDPOINT`（または `FOUNDRY_ACCOUNT_ENDPOINT`）にリソースルート URL（例: `https://<foundry-resource>.services.ai.azure.com`。クライアントが自動で `/openai/v1/responses` を付与するため、**末尾に `/openai/v1` は付けないでください**）を記入し、`az login` を行います（Entra ID キーレス認証・`store=false`）。
2. モデルデプロイ名は `--models` で指定します（既定: `gpt-6.1-terra gpt-6-luna`）。独自デプロイ名を使う場合、料金推計テーブル（`scripts/nlp/tier1_foundry_extractor.py` の `MODEL_PRICING_USD_PER_1M`）の接頭辞に一致する名前（例: `gpt-6.1-terra-...` / `gpt-6-luna-...`）である必要があります。

```bash
# 5 件スモークテスト
uv run python -m scripts.nlp.run_tier1_benchmark --smoke 5 \
  --models gpt-6.1-terra gpt-6-luna

# 300 件ベンチマーク本実行
uv run python -m scripts.nlp.run_tier1_benchmark --models gpt-6.1-terra gpt-6-luna
```

## Tier 2：Microsoft Fabric 標準展開手順（REST エンジン一本道）

本手順は追加パッケージ不要・実測済みの **REST エンジン** を標準経路として、空のワークスペースから評価・Power BI レポート配置までを一本道で実行します。Semantic Model は、初回展開・A2/A3 評価用の **16 表モデル（`sm_contoso_coffee_eval.SemanticModel`：16 表・18 リレーション・27 DAX メジャー、`fact_axis_a_eval_results` 非依存）** と、評価後の Power BI レポート用の **17 表モデル（`sm_contoso_coffee.SemanticModel`：17 表・18 リレーション・40 明示 DAX メジャー）** に分離しています。

### Step 1. 空のワークスペース・Lakehouse 作成と `.env` 設定

1. Microsoft Fabric 上に専用の空ワークスペースを作成し、Lakehouse（推奨名: `lh_contoso_coffee`）を作成します。
2. `.env.example` を `.env` にコピーし、`FABRIC_WORKSPACE_ID`・`FABRIC_LAKEHOUSE_ID`（必要に応じて `AZURE_SUBSCRIPTION_ID`・`AZURE_RESOURCE_GROUP`・`FABRIC_CAPACITY_NAME`）を記入します。
3. `FABRIC_REPRO_WORKSPACE_ID` を使って別ワークスペースへ展開する場合:
   - `--use-repro-workspace` 対応コマンド（`upload_to_onelake`・`deploy_fabric_items`・`deploy_pbi_report`・`deploy_with_fabric_cicd`）には `--use-repro-workspace` を付与し、`FABRIC_LAKEHOUSE_ID` も再現用ワークスペース内の Lakehouse GUID に揃えます。
   - `FABRIC_WORKSPACE_ID` を直接参照するコマンド（`deploy_data_agents`・`run_axis_a_eval`）では、実行時のみ PowerShell の `$env:FABRIC_WORKSPACE_ID = $env:FABRIC_REPRO_WORKSPACE_ID` （bash は `FABRIC_WORKSPACE_ID="$FABRIC_REPRO_WORKSPACE_ID" ...`）で対象ワークスペースを切り替えてください（なお `capacity_ops` は `AZURE_SUBSCRIPTION_ID`・`AZURE_RESOURCE_GROUP`・`FABRIC_CAPACITY_NAME` を参照します）。

### Step 2. OneLake 転送 ＆ パリティ基準値 JSON 自動生成

転送前に Contoso 原本および全 10 本の Gold Parquet の存在・スキーマをプリフライト検証し、`data/processed/gold/local_parity_baseline.json` を自動生成したうえで一括転送します:

```bash
uv run python -m scripts.fabric.upload_to_onelake \
  --raw-data-root data/raw/contoso-coffee-dummy-data/contoso-coffee-dummy-data/data
```

### Step 3. Bronze（A0）→ Gold（A1）Notebook の配置＆実行

REST 一括配置だけでは Notebook は実行されないため、以下のコマンドで配置と実行を順に行います（`nb_01_build_gold_a1` は `local_parity_baseline.json` がある場合は 100% 厳密一致を検証し、未配置の場合でもクラッシュせず警告を出してパリティ突合のみスキップします）:

```bash
uv run python -m scripts.fabric.deploy_fabric_items deploy-run-a0
uv run python -m scripts.fabric.deploy_fabric_items deploy-run-a1
```

### Step 4. 評価用 16 表 Semantic Model の配置＆更新

既定の `--variant eval` により、未作成の評価結果テーブルに依存しない 16 表モデル（`sm_contoso_coffee_eval.SemanticModel`）を `sm_contoso_coffee` として配置し、SQL 分析エンドポイント同期と Direct Lake 更新を実行します:

```bash
uv run python -m scripts.fabric.deploy_fabric_items deploy-sm --variant eval
```

### Step 5. Fabric IQ Ontology ＆ Fabric Data Agent の配置

```bash
uv run python -m scripts.fabric.deploy_fabric_items deploy-ont \
  --path fabric/ontologies/ont_spike_g0.Ontology
uv run python -m scripts.fabric.deploy_fabric_items deploy-ont \
  --path fabric/ontologies/ont_contoso_coffee.Ontology
uv run python -m scripts.fabric.deploy_data_agents
```

> 補足: Notebook・評価用モデル・Ontology・Data Agent の**定義配置のみ**を一括実行したい場合は `uv run python -m fabric.cicd.deploy_with_fabric_cicd --engine rest` も利用できます（Notebook の実行自体は Step 3 の `deploy-run-a0` / `deploy-run-a1` が別途必要です）。

### Step 6. 30 問 × 4 段階（120 評価ケース）自動評価の実行

Git 管理されている著者実測スナップショット（`foundry/eval/axis_a/axis_a_summary_snapshot.json`）を上書きせず、かつ他ワークスペースの既存チェックポイント（`--raw-jsonl`）を再利用しないよう、`--raw-jsonl`・`--parquet-out`・`--snapshot-out` をすべて専用パスへ分けて実行します（同じ `--raw-jsonl` を別ワークスペースで再実行する場合は `--force` を付与してください）:

```bash
uv run python -m foundry.eval.axis_a.run_axis_a_eval \
  --raw-jsonl data/processed/eval_axis_a/my_raw_responses.jsonl \
  --parquet-out data/processed/eval_axis_a/my_fact_axis_a_eval_results.parquet \
  --snapshot-out data/processed/eval_axis_a/my_axis_a_snapshot.json
```

### Step 7. 評価結果 Delta 化・レポート用 17 表 Semantic Model 更新・PBIR 配置

Step 6 で出力した評価結果 Parquet を Lakehouse の Managed Delta テーブルへロードし、レポート用 17 表モデル（`sm_contoso_coffee.SemanticModel`）へ更新・DAX 一致検証のうえ、3 ページの PBIR レポート（`rpt_contoso_casebook`）を配置します:

```bash
uv run python -m scripts.fabric.deploy_pbi_report --all \
  --parquet data/processed/eval_axis_a/my_fact_axis_a_eval_results.parquet \
  --snapshot data/processed/eval_axis_a/my_axis_a_snapshot.json
```

> 16 表の評価用 `sm_contoso_coffee` を残したまま別名でレポート用 17 表モデルを併設したい場合は、`--semantic-model-name sm_contoso_coffee_report` を追加してください。

### Step 8（任意）. Fabric AI Functions 300 件ベンチマークの配置＆実行

```bash
uv run python -m scripts.fabric.deploy_fabric_items deploy-run-ai
```

### Step 9. 検証終了後の Capacity 停止（Pause）

```bash
uv run python -m scripts.fabric.capacity_ops pause
```

## 別の展開経路：`fabric-cicd`（CI/CD ランナー向け・別途導入）

標準の `--engine rest` は `.env` からランタイムで SQL 分析エンドポイント等を解決し、`fabric/parameter.yml` を使わずに追加依存ゼロで配置します。一方、CI/CD ランナー等で Microsoft 公式 `fabric-cicd` による `fabric/parameter.yml`（`$workspace.$id` / `$ENV:<VAR>`）置換を使いたい場合は、以下の別経路を利用してください。

- `fabric-cicd` は `pyproject.toml` の標準依存に含まれていません。別途専用仮想環境または CI ランナーに `pip install fabric-cicd`（または `uv pip install fabric-cicd`）を導入してください。
- `--sm-variant`（既定 `eval`）により、一時ステージング経由で選択した 1 変種のみを `sm_contoso_coffee` として公開します（初回展開で 17 表レポート版が混入しません）。
- `fabric-cicd` の既定スコープは `Notebook` / `SemanticModel` / `Ontology` / `DataAgent` の 4 種で、**Power BI `Report` は含まれません**（評価結果テーブル投入後に `--sm-variant report --include-report` を付けるか、`scripts.fabric.deploy_pbi_report --all` で別途展開してください）。
- `fabric-cicd` による配置でも Notebook は自動実行されません。配置後にポータルまたは `deploy_fabric_items deploy-run-a0` / `deploy-run-a1` で実行してください。

```bash
# $ENV:<VAR> 変数を事前 export（PowerShell では各変数を $env: に設定）
set -a && source .env && set +a
uv run python -m fabric.cicd.deploy_with_fabric_cicd --engine fabric-cicd

# 再現検証用ワークスペース（FABRIC_REPRO_WORKSPACE_ID）へ展開する場合
uv run python -m fabric.cicd.deploy_with_fabric_cicd --engine fabric-cicd --use-repro-workspace
```

## ライセンス・権利区分

| 区分 | 対象 | 適用ライセンス・クレジット |
|---|---|---|
| ① 自作コード・Fabric 定義・評価ハーネス | `scripts/`・`fabric/`（Notebook / TMDL / Ontology / Data Agent / PBIR）・`foundry/eval/axis_a/*.py`・`tests/` | **MIT License**（ルート直下の [`LICENSE`](LICENSE) を参照） |
| ② Contoso Coffee ダミーデータおよび派生評価データ | Contoso Coffee v1.0.0 原本・`foundry/eval/axis_a/*.jsonl` 等の加工評価データ | **CC BY 4.0**（出典: Zenn × Microsoft Fabric 記事投稿コンテスト ダミーデータ v1.0.0、日本マイクロソフト株式会社） |
| ③ 気象庁データ（全 14 観測所・2024-01〜2026-10） | `scripts/external/jma_fetcher.py` による取得・加工データ | **公共データ利用規約（第 1.0 版）**（出典: 気象庁ホームページ「過去の気象データ検索」https://www.data.jma.go.jp/stats/etrn/index.php を加工。過去の気象実測値分析であり気象予報業務とは無関係） |
| ④ 政府統計の総合窓口（e-Stat 家計調査） | `scripts/external/estat_loader.py` の公表日監査・API 連携 | **政府統計クレジット**（総務省統計局「家計調査（家計収支編・二人以上の世帯）」公表履歴・予定参照。「このサービスは、政府統計総合窓口(e-Stat)のAPI機能を使用していますが、サービスの内容は国によって保証されたものではありません。」） |
| ⑤ 記事用スクリーンショット・図版 | `articles/article-1/images/`・`articles/article-1/charts/` | **記事検証資料**（図版 7 枚 `fig00`〜`fig06` は本リポジトリのスクリプトで再生成可能。`fig00` の公式 Microsoft Fabric / Azure アイコンおよびポータル画面 5 枚 `slot01`〜`slot05` の製品 UI 権利は Microsoft に帰属し、元キャプチャ・アイコン原本 SVG は非公開） |
