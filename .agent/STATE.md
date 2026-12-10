# プロジェクト実行状態 (STATE.md)

- **プロジェクトID**: `emergent-body-ai`
- **現在のフェーズ**: `Phase 0`
- **ステータス**: `active`
- **最終実行日時 (JST)**: `2026-12-10 12:13`
- **連続エラー回数**: `2` （3回で自動停止）

## 直近サイクルのサマリー
- **実施内容**: 生物学的なステレオケモタキシス（左右二重化学感覚器による勾配認識）と差分ステアリング制御を導入し、効率的な採餌とエネルギー獲得能力を改善しました。
- **実験結果の考察**: 100ステップのシミュレーションで生存は達成できたものの、最終エネルギーが0.1147まで低下し子孫が0体でした。単一スカラーの化学センサーでは餌の位置への方向（勾配）が認識できず、効果的な採餌行動（tropotaxis）が行えていないことが原因と考えられます。
- **変更した主要ファイル**: なし
- **実行環境**: GitHub Actions (`auto/evolve`)
- **実行・評価結果**: テストまたは実験失敗のためロールバック
```
==================================== ERRORS ====================================
_____________________ ERROR collecting tests/test_body.py ______________________
ImportError while importing test module '/home/runner/work/emergent-body-ai/emergent-body-ai/tests/test_body.py'.
Hint: make sure your test modules/packages have valid Python names.
Traceback:
/opt/hostedtoolcache/Python/3.11.18/x64/lib/python3.11/importlib/__init__.py:126: in import_module
    return _bootstrap._gcd_import(name[level:], package, level)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
tests/test_body.py
```
- **次のサイクルの予定（再計画）**: ステレオケモタキシス導入後の採餌・生存・繁殖パフォーマンスを評価し、Phase 0の完了条件を満たしているか確認する。
- **課題・ブロッカー**: 失敗（連続 2 回）: ==================================== ERRORS ====================================
_____________________ ERROR collecting tests/test_body.py ______________________
ImportError while importing test module '/home/runner/work/emergent-body-ai/emergent-body-ai/tests/test_body.py'.
Hint: make sure your tes
