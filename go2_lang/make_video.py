"""Assemble the submission video (1280x720, 50 fps) from the clips in outputs/.

    python -m go2_lang.make_video --summary outputs/summary.json
"""

import argparse
import json
import subprocess
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image

from go2_lang import overlay

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
W, H, FPS = 1280, 720, 50
WHITE, BLUE, YELLOW, GREY = (255, 255, 255), (140, 200, 255), (255, 220, 120), (190, 190, 190)


def card(path, seconds, lines, sub=None, image=None):
    frame = overlay.title_card(W, H, lines, sub, y0=70 if image is not None else None)
    if image is not None:
        img = Image.fromarray(frame)
        pic = Image.open(image).convert("RGB")
        pic.thumbnail((W - 120, 400))
        img.paste(pic, ((W - pic.width) // 2, H - pic.height - 60))
        frame = np.asarray(img)
    imageio.mimsave(path, [frame] * int(seconds * FPS), fps=FPS, quality=8, macro_block_size=8)
    return path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--summary", default=str(OUT / "summary.json"))
    p.add_argument("--out", default=str(OUT / "PAI最終課題_Sabercon.mp4"))
    args = p.parse_args()
    S = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    tmp = OUT / "video_parts"
    tmp.mkdir(exist_ok=True)

    parts = [
        card(tmp / "00_title.mp4", 4.5, [
            ("言葉で指示できる四足ロボット", 54, WHITE),
            ("Gemini Robotics-ER × 強化学習歩行ポリシー", 34, BLUE),
            ("Genesis 1.5 / Unitree Go2 / PPO (rsl_rl)", 26, GREY),
        ], sub="PAI応用2 最終課題  Sabercon   ※ロボットの映像はすべて 2 倍速再生"),
        card(tmp / "01_arch.mp4", 6.5, [
            ("システム構成", 40, YELLOW),
            ("俯瞰カメラ画像 → Gemini Robotics-ER: 物体をポインティングして地図化", 26, WHITE),
            ("日本語の指示 → Gemini Robotics-ER: スキル列(JSON)を計画 → 検証・自己修正", 26, WHITE),
            ("スキル実行器 (go_to / circle / push_box …) → 速度指令 (vx, vy, ωz)", 26, WHITE),
            ("PPOで学習した全方向・耐外乱歩行ポリシー → 12関節 @50Hz", 26, WHITE),
        ]),
        card(tmp / "02_rl.mp4", 4.5, [
            ("① 強化学習で全方向歩行を獲得", 40, YELLOW),
            (f"4096 並列環境 × {S['iters']} iteration（約 {S['train_min']:.0f} 分, RTX 4070 Ti）", 26, WHITE),
            ("外乱・持続外力・摩擦/質量/モータ強度ランダム化・非対称Actor-Critic", 24, GREY),
        ], image=ROOT / "docs" / "fig" / "learning_curves.png"),
        OUT / "progress.mp4",
        card(tmp / "03_push.mp4", 3.0, [
            ("② 外乱耐性", 40, YELLOW),
            (f"歩行中のランダムな押し 1.5 m/s: 生存率 {S['push15']:.0f}%（外乱なしで学習: {S['push15_base']:.0f}%）", 26, WHITE),
            ("評価条件: 摩擦・ペイロード・モータ強度・観測ノイズをランダム化、512 環境", 22, GREY),
        ]),
        OUT / "push.mp4",
        card(tmp / "04_lang.mp4", 3.5, [
            ("③ 言語指示によるタスク実行", 40, YELLOW),
            ("座標は与えない: 俯瞰画像だけから Gemini が物体を見つけて計画する", 26, WHITE),
        ]),
        OUT / "s1_circle.mp4",
        OUT / "s3_omni.mp4",
        card(tmp / "05_contact.mp4", 3.0, [
            ("④ 接触を伴うタスク: 箱の押し運搬", 40, YELLOW),
            ("箱押しは学習していない歩行ポリシーを、そのまま押し作業に転用", 26, WHITE),
        ]),
        OUT / "s2_push.mp4",
        card(tmp / "06_safety.mp4", 2.5, [("⑤ 安全性: 実行できない指示は拒否", 40, YELLOW)]),
        OUT / "s4_refuse.mp4",
        card(tmp / "07_result.mp4", 7.0, [
            ("結果まとめ", 40, YELLOW),
            (f"速度追従誤差(前進0.5m/s): {S['trk05']:.3f} m/s ／ 旋回1.0rad/s: {S['trk_turn']:.3f} rad/s", 25, WHITE),
            (f"押し 1.5 m/s からの生存率: {S['push15']:.0f}%（外乱なし学習 {S['push15_base']:.0f}%）", 25, WHITE),
            (f"物体ポインティング誤差: 平均 {S['perc_err_cm']:.0f} cm ／ 言語デモ {S['demo_ok']}/{S['demo_n']} 成功", 25, WHITE),
            (f"箱の最終位置とゴール中心の距離: {S['box_err_cm']:.0f} cm", 25, WHITE),
        ], sub="コード・レポート: GitHub リポジトリ参照"),
    ]
    listfile = tmp / "list.txt"
    listfile.write_text("".join(f"file '{Path(p).as_posix()}'\n" for p in parts), encoding="utf-8")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(listfile),
                    "-vf", f"scale={W}:{H},fps={FPS},format=yuv420p", "-c:v", "libx264", "-crf", "20", "-preset", "medium",
                    "-movflags", "+faststart", args.out], check=True)
    dur = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", args.out],
                         capture_output=True, text=True).stdout.strip()
    print("video:", args.out, "duration", dur)


if __name__ == "__main__":
    main()
