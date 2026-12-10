# 言葉で指示できる四足ロボット — Gemini Robotics-ER × 強化学習歩行ポリシー

Physical AI 応用編2 最終課題（omnicampus: Sabercon）

- 動画（2 倍速）: https://youtu.be/dygiDu9ENYA
- レポート: [docs/PAI応用2最終課題_Sabercon.pdf](docs/PAI応用2最終課題_Sabercon.pdf)

日本語の自由文の指示（例：「赤い箱を緑のゴールまで押して運んで」）を、
**俯瞰カメラ画像 → Gemini Robotics-ER による物体ポインティング → スキル列の計画 → 幾何学的なスキル実行器 → PPO で学習した全方向歩行ポリシー**
の順に処理し、Genesis 上の Unitree Go2 に実行させるシステムです。

```
 overhead RGB ──► Gemini Robotics-ER (pointing) ──► object map (x, y)
 instruction ───► Gemini Robotics-ER (planning) ──► JSON skill plan ──► validator (+ self-correction)
                                                         │
                                                         ▼
                    skill executor (go_to / circle / push_box / walk / turn / face / wait)
                                                         │ (vx, vy, ωz) @ 50 Hz
                                                         ▼
                    PPO locomotion policy (MLP 512-256-128) ──► 12 joint PD targets ──► Genesis
```

## 構成

| ファイル | 内容 |
|---|---|
| `go2_lang/config.py` | 環境・報酬・指令範囲・PPO 設定 |
| `go2_lang/env.py` | 全方向指令・外乱（押し／持続外力）・ドメインランダム化・非対称 Actor-Critic 用特権観測を持つ Go2 環境 |
| `go2_lang/train.py` | rsl_rl PPO による学習（外乱カリキュラム） |
| `go2_lang/evaluate.py` | 速度追従誤差と外乱生存率の定量評価 |
| `go2_lang/planner.py` | Gemini Robotics-ER による物体ポインティング＋スキル計画、スキーマ検証と自己修正ループ、応答キャッシュ |
| `go2_lang/executor.py` | スキル → 速度指令の閉ループ制御器（箱押しは接近→整列→押し→再接近の状態機械） |
| `go2_lang/demo.py` | 言語指示デモ（動画・ログ出力） |
| `go2_lang/showcase.py` | 学習進捗・外乱耐性のクリップ |
| `plans/` | Gemini の全リクエスト／レスポンス（オフライン再生用） |
| `logs/go2-omni/` | 学習済みポリシーと設定 |

## 再現手順

```bash
python -m venv venv && venv\Scripts\activate          # Python 3.12
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

python -m go2_lang.train -e go2-omni -B 4096 --max-iterations 1000           # 学習（RTX 4070 Ti で約 11 分）
python -m go2_lang.train -e go2-omni-nopush -B 4096 --max-iterations 1000 --no-robust   # 比較用（外乱・ランダム化なし）
python -m go2_lang.evaluate -e go2-omni --ckpt 999 [--nominal]               # 定量評価
set GEMINI_API_KEY=...                                                       # 自分の API キー（リポジトリには含めない）
python -m go2_lang.demo -e go2-omni --ckpt 999                               # 言語指示デモ（outputs/ に動画とログ）
python -m go2_lang.demo -e go2-omni --ckpt 999 --offline                     # 保存済みの Gemini 応答で再生（API キー不要）
python -m go2_lang.showcase -e go2-omni --ckpts 0 50 200 999 --final 999     # 学習進捗・外乱テストのクリップ
python docs/make_figures.py && python docs/build_report.py --ckpt 999 --iters 1000 --train-time "約 11 分"
```

## 主な結果（詳細は `docs/PAI応用2最終課題_Sabercon.pdf`）

| 項目 | 結果 |
|---|---|
| 速度追従誤差（摩擦・質量・モータ強度・観測ノイズをランダム化、512 環境） | 前進 0.5 m/s: 0.062 m/s ／ 横 0.4 m/s: 0.064 m/s ／ 旋回 1.0 rad/s: 0.122 rad/s、転倒 0% |
| 歩行中の押し 1.5 m/s からの生存率（ランダム化条件） | **97.7%**（外乱・ランダム化なしで学習: 25.8%） |
| 同（標称条件） | **100%**（同: 38.5%） |
| Gemini Robotics-ER のポインティング誤差 | 箱 3.1 cm ／ ゴール 0.1 cm ／ 柱 9.6〜12.7 cm（柱は透視による視差） |
| 言語指示デモ | 4/4 成功（周回＋移動、箱の押し運搬、全方向移動＋外乱、実行不能な指示の拒否） |

動画は 2 倍速です。学習済みモデル: `logs/go2-omni/model_999.pt`（比較用: `logs/go2-omni-nopush/model_999.pt`）。

## ベースラインと差分

Genesis 公式 `examples/locomotion`（0.5 m/s 前進のみ）および講座サンプル
「[Genesis] 1時間で4脚ロボットの強化学習の環境構築」「ChatGPT APIによる自然言語ロボット操作」を出発点に、
全方向指令・外乱／ドメインランダム化・非対称 Actor-Critic・接触報酬・VLM 認識・スキル計画・箱押し（接触を伴うロコマニピュレーション）を追加しました。
