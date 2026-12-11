# プロジェクト実行状態 (STATE.md)

- **プロジェクトID**: `emergent-body-ai`
- **現在のフェーズ**: `Phase 0`
- **ステータス**: `active`
- **最終実行日時 (JST)**: `2026-12-11 19:21`
- **連続エラー回数**: `0` （3回で自動停止）

## 直近サイクルのサマリー
- **実施内容**: 生物学的な走向性（Tropotaxis）に基づき、左右対をなす化学感覚受容体シグナル算出機能をChemicalSensorに追加し、コントローラが餌の集中する方向へ向く操舵制御を可能に改善しました。
- **実験結果の考察**: 前回の実験では100ステップの生存は達成されたものの、最終エネルギーは0.1147に低下し繁殖回数は0回でした。これは単一スカラーの距離シグナルでは餌への方向情報が不足しており、効率的な走化性（Chemotaxis）行動が得られていなかったことが要因と考えられます。
- **変更した主要ファイル**: src/emergent_body_ai/sensors.py, src/emergent_body_ai/controller.py, experiments/run_phase0.py, tests/test_sensors.py, tests/test_controller.py
- **実行環境**: GitHub Actions (`auto/evolve`)
- **実行・評価結果**: pytest 成功 (`14 passed in 0.04s`) / 実験 1 件成功
- **次のサイクルの予定（再計画）**: 走向性機能の導入によりエージェントが効率よく採餌し、エネルギー獲得と生殖行動（offspring_count > 0）が発生するかメトリクスを評価・微調整する。
- **課題・ブロッカー**: なし
