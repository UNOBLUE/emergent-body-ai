# プロジェクト実行状態 (STATE.md)

- **プロジェクトID**: `emergent-body-ai`
- **現在のフェーズ**: `Phase 3` (`ready` / Phase 2 完了)
- **ステータス**: `active`
- **最終実行日時 (JST)**: `2026-12-11 21:30`
- **連続エラー回数**: `0` （3回で自動停止）

## 直近サイクルのサマリー
- **実施内容**: Phase 2（学習可能な神経系の進化）を実装・完了。`genome.py` へ可塑性・記憶パラメータ（`plasticity_enabled`, `learning_rate`, `hebbian_coeff`, `oja_decay`, `homeostatic_mod_gain`, `memory_decay`）を追加し、`nervous_system.py` に不変の遺伝重みと分離された生涯可変重み `plastic_weights`・エリジビリティトレース `eligibility_traces`・内部状態調節型 Hebbian-Oja 可塑性 `apply_plasticity()`・`reset_memory()` を実装。さらに `experiments/run_phase2.py` で A（固定回路）/ B（生涯学習・規則固定）/ C（学習能力進化）の3群比較実験を構築した。
- **変更した主要ファイル**: `src/emergent_body_ai/genome.py`, `src/emergent_body_ai/nervous_system.py`, `experiments/run_phase2.py`, `experiments/phase2_metrics.json`, `experiments/phase2_trajectory.svg`, `tests/test_phase2.py`, `.agent/PLAN.md`, `.agent/STATE.md`
- **実行・評価結果**: `pytest` 29件全パス（2.41s）。`run_phase2.py`（500ステップ / seed=42）にて、A（`births: 579, drive: 0.11292`）< B（`births: 719, drive: 0.105168`）< C（`births: 1091, drive: 0.091215`）となり、学習能力の進化による適応度向上を確認。
- **次のサイクルの予定（再計画）**: Phase 3（予測・内部モデル・内発的動機・自発的探索と目標形成）の実装へ進む。
- **課題・ブロッカー**: なし
