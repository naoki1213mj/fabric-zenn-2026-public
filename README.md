# fabric-zenn-2026-public

Zenn × Microsoft Fabric 記事投稿コンテスト 2026 向けの再現コード・Fabric アイテム定義（Lakehouse / Notebooks / Direct Lake Semantic Model / Fabric IQ Ontology / Fabric Data Agent / `fabric-cicd`）・評価ハーネス一式です。

> **位置づけ・データ境界の明記**: 本リポジトリは Microsoft 社員による個人検証の成果物です。公式配布ダミーデータ（Contoso Coffee）・公開オープンデータ（気象庁・e-Stat）と、本検証で自作した正規化・評価・再現スクリプトの境界を明確に分離しています。

## 再現ティア（Tier 0〜Tier 2）

| Tier | 必要な環境 | 再現できる範囲 |
|---|---|---|
| **Tier 0** | ローカル Python または Fabric 試用版のみ（有償容量不要） | Contoso Coffee 取得・営業時間矛盾検証・Excel 8 書式正規化・気象庁全 14 観測所結合＆天気補正売上残差・e-Stat point-in-time 結合・正規表現 `text_entity_link`・`nb_00_load_bronze_a0` / `nb_01_build_gold_a1`・Direct Lake Semantic Model（`sm_contoso_coffee`） |
| **Tier 1** | Tier 0 ＋ 自前 Microsoft Foundry モデル（Azure） | 問い合わせ 300 件ゴールドに対する Microsoft Foundry（`gpt-6.1-terra` / `gpt-6-luna`）直接呼出ベンチマーク（Entra ID キーレス認証・`store=false`） |
| **Tier 2** | 有償 Fabric Capacity（F2 以上） | Fabric AI Functions（`nb_02_ai_functions_300`）・Fabric IQ Ontology（`ont_contoso_coffee`）・Fabric Data Agent（`da_contoso_a0`〜`a3`）・30 問 × 4 段階の自動評価・Power BI PBIR レポート・`fabric-cicd` フル展開 |

*Microsoft Learn 確認日: `2026-12-12`*

- [Fabric trial capacity](https://learn.microsoft.com/en-us/fabric/fundamentals/fabric-trial)
- [Fabric features by SKU](https://learn.microsoft.com/en-us/fabric/enterprise/fabric-features)
- [AI Functions overview](https://learn.microsoft.com/en-us/fabric/data-science/ai-functions/overview)
- [Fabric data agent concepts](https://learn.microsoft.com/en-us/fabric/data-science/concept-data-agent)

## クイックスタート（Tier 0：ローカル完結・クラウド不要）

Python 3.11〜3.13（推奨 3.13、Microsoft Fabric Spark Runtime 2.0 既定準拠）および [`uv`](https://docs.astral.sh/uv/) を使用します。

```bash
# 1. 依存関係の同期
uv sync

# 2. 単体テスト・Lint・Tier 0 互換性静的検証
uv run pytest
uv run ruff check .
uv run python -m scripts.fabric.verify_tier0_compat

# 3. Contoso Coffee 一次探索・Gold Parquet 一括生成
uv run python -m scripts.contoso.explore
uv run python scripts/pipeline/__init__.py
uv run python -m scripts.external.jma_fetcher
uv run python -m scripts.pipeline.weather_residual
uv run python -m scripts.nlp.text_entity_link
```

## 空の Microsoft Fabric ワークスペースへの展開

1. `.env.example` を `.env` へコピーし、ご自身のワークスペース GUID や Lakehouse GUID を記入します（`.env` は `.gitignore` 済みです）。
2. OneLake へ原本データと Gold Parquet をアップロードします:
   ```bash
   uv run python -m scripts.fabric.upload_to_onelake --raw-data-root data/raw/contoso-coffee-dummy-data/contoso-coffee-dummy-data/data
   ```
3. `fabric/parameter.yml`（機微 ID ゼロ・`$workspace.$id` / `$ENV:` 置換）を使って展開します:
   ```bash
   # 標準 REST エンジン（追加依存なし・.env を自動読込）
   uv run python -m fabric.cicd.deploy_with_fabric_cicd --engine rest

   # または fabric-cicd 導入済み環境 / CI ランナー（$ENV: 変数を事前 export）
   set -a && source .env && set +a
   uv run python -m fabric.cicd.deploy_with_fabric_cicd --engine fabric-cicd
   ```

## データライセンス・クレジット

- **Contoso Coffee ダミーデータ（v1.0.0）**: CC BY 4.0（日本マイクロソフト株式会社）
- **気象庁データ**: 公共データ利用規約（第 1.0 版）に基づき出典・加工の旨を明記（独自予報は行わず公表値を利用）
- **政府統計の総合窓口（e-Stat 家計調査）**: 所定クレジット表記を記載し、公表遅延による未来情報リークを point-in-time 結合で防止
