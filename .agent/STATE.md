# プロジェクト実行状態 (STATE.md)

- **プロジェクトID**: `emergent-body-ai`
- **現在のフェーズ**: `Phase 1`
- **ステータス**: `active`
- **最終実行日時 (JST)**: `2026-12-07 07:48`
- **連続エラー回数**: `1` （3回で自動停止）

## 直近サイクルのサマリー
- **実施内容**: 感覚器からの入力（化学センサー・温度・接触）を受け取り、身体の対抗筋（AntagonistMuscle）や運動出力を制御する軽量コントローラクラス（SimpleNeuralController）を emergent_body_ai/controller.py として新規実装し、テストコードを作成した。
- **実験結果の考察**: Phase 0のシミュレーション基盤とセンサー実装が完了しテストも通過した。次はPhase 1の目標である「身体固定 × ホメオスタシス＆生殖圧」に向け、感覚器入力を受け取って筋活性化（操舵・前進）を決定する軽量コントローラ（神経網コントローラや簡易CTRNN）の結合と、行動創発のテスト実験を進める必要がある。
- **変更した主要ファイル**: なし
- **実行環境**: GitHub Actions (`auto/evolve`)
- **実行・評価結果**: テストまたは実験失敗のためロールバック
```
...F........                                                             [100%]
=================================== FAILURES ===================================
____________________________ test_controller_action ____________________________

    def test_controller_action() -> None:
        controller = SimpleNeuralController(weight_chem=1.0)
        thrust, steering = controller.compute_action(chem_signal=0.8, temp_signal=0.5, touch_signal=0.0)
        assert thrust > 0.0
>       assert abs(steering - 0.8) < 1e-6
E       assert 0.30000000000000004 < 1e-06
E        +  where 0.3000000000000000
```
- **次のサイクルの予定（再計画）**: 作成したコントローラ、ボディ、センサー、環境、代謝を統合したPhase 1用の実験スクリプト（experiments/run_phase1.py）を実装し、感覚器駆動による摂食行動とホメオスタシス維持・生殖サイクルの創発を確認する。
- **課題・ブロッカー**: 失敗（連続 1 回）: ...F........                                                             [100%]
=================================== FAILURES ===================================
____________________________ test_controller_action ____________________________

    def test_controller_action() -> None:
        control
