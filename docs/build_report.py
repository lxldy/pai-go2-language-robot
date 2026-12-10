"""Fill report_template.html with results and print it to PDF with a headless Chromium browser.

    python docs/build_report.py --youtube URL --github URL --ckpt 1000 --iters 1000 --train-time "約25分"
"""

import argparse
import html
import json
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
]


def table(headers, rows, num_cols=()):
    h = "".join(f"<th>{c}</th>" for c in headers)
    body = ""
    for r in rows:
        body += "<tr>" + "".join(
            f'<td class="num">{c}</td>' if i in num_cols else f"<td>{c}</td>" for i, c in enumerate(r)
        ) + "</tr>"
    return f"<table><tr>{h}</tr>{body}</table>"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--youtube", default="(提出時に記入)")
    p.add_argument("--github", default="(提出時に記入)")
    p.add_argument("--exp", default="go2-omni")
    p.add_argument("--ckpt", type=int, required=True)
    p.add_argument("--iters", type=int, required=True)
    p.add_argument("--train-time", required=True)
    p.add_argument("--discussion", default=str(DOCS / "discussion.html"))
    p.add_argument("--out", default=str(DOCS / "PAI応用2最終課題_Sabercon.pdf"))
    args = p.parse_args()

    out_dir = ROOT / "outputs"
    ev = json.loads((out_dir / f"eval_{args.exp}_{args.ckpt}.json").read_text(encoding="utf-8"))
    tr_rows = [[k, f"{v['lin_err']:.3f}", f"{v['ang_err']:.3f}", f"{100 * v['fall_rate']:.1f}%"] for k, v in ev["tracking"].items()]
    tracking = "<p>表1 本手法の速度追従誤差（512 環境、摩擦・ペイロード・モータ強度・観測ノイズをランダム化、指令開始 1 秒後から 5 秒間の平均、外乱なし）</p>" + table(
        ["指令", "並進誤差 [m/s]", "旋回誤差 [rad/s]", "転倒率"], tr_rows, (1, 2, 3)
    )
    def load_eval(exp, nominal):
        f = out_dir / f"eval_{exp}_{args.ckpt}{'_nominal' if nominal else ''}.json"
        return json.loads(f.read_text(encoding="utf-8"))["push"] if f.exists() else None

    cols = [("外乱なし学習<br>標称", load_eval(args.exp + "-nopush", True)), ("本手法<br>標称", load_eval(args.exp, True)),
            ("外乱なし学習<br>ランダム化", load_eval(args.exp + "-nopush", False)), ("本手法<br>ランダム化", ev["push"])]
    cols = [(n, c) for n, c in cols if c is not None]
    push_rows = [[f"{float(k):.1f} m/s"] + [f"{100 * c[k]:.1f}%" for _, c in cols] for k in ev["push"]]
    push = ("<p>表2 外乱からの生存率。0.5 m/s で歩行中、t=2 s に水平方向ランダムの速度インパルスを胴体へ与え、5 秒後に転倒していない割合（各 512 環境）。"
            "「標称」は名目の物理パラメータ・観測ノイズなし、「ランダム化」は摩擦・ペイロード・モータ強度・観測ノイズを学習時と同じ範囲でランダム化した条件。"
            "比較対象は同じ報酬・同じ反復数で、外乱とランダム化だけを除いて学習したポリシー。</p>"
            + table(["インパルス"] + [n for n, _ in cols], push_rows, tuple(range(1, len(cols) + 1))))
    demo = []
    for f in sorted(out_dir.glob("demo_results_*.json")):
        demo += json.loads(f.read_text(encoding="utf-8"))
    seen, rows, perc_rows, plan_ex = set(), [], [], ""
    for r in demo:
        if r["name"] in seen:
            continue
        seen.add(r["name"])
        extra = f"箱とゴール中心の距離 {r['box_goal_error_m']:.2f} m" if "box_goal_error_m" in r else ""
        refused = not r["plan"]
        rows.append([
            r["name"], html.escape(r["instruction"]),
            "<br>".join(html.escape(s) for s in r["plan"]) if not refused else "（空の計画）",
            ("拒否（期待どおり）" if refused and r["success"] else ("成功" if r["success"] else ("転倒" if r["fell"] else "未完了"))),
            "—" if refused else f"{r['time_s']:.1f}",
            ("Gemini: " + html.escape(r["reasoning"])) if refused else extra,
        ])
        if not perc_rows:
            perc_rows = [[k, f"{v:.3f}"] for k, v in r["perception_error_m"].items()]
            perc_lat = r["perception_latency_s"]
        if "box" in " ".join(r["plan"]) and not plan_ex:
            plan_ex = (f"<div class='box'><b>例:</b> 「{html.escape(r['instruction'])}」 → Gemini の推論: {html.escape(r['reasoning'])}<br>"
                       f"<code>{html.escape(' → '.join(r['plan']))}</code>（計画 {r['planner_latency_s']:.1f} 秒、試行 {r['planner_attempts']} 回、モデル {r['planner_model']}）</div>")
    demo_tbl = "<p>表4 言語指示デモの結果（シミュレーション時間）</p>" + table(
        ["シナリオ", "指示文", "Gemini が生成したスキル列", "結果", "時間 [s]", "備考"], rows, (4,)
    )
    perception = ""
    if perc_rows:
        perception = (
            "<figure><img src='fig/perception.png' style='max-width:46%'><figcaption>図2 Gemini Robotics-ER が指し示した点（白丸）</figcaption></figure>"
            f"<p>表3 ポインティング結果を床平面へ逆投影した位置と、シミュレータ上の正解位置との誤差（応答時間 {perc_lat:.1f} 秒）</p>"
            + table(["物体", "位置誤差 [m]"], perc_rows, (1,))
        )

    disc = Path(args.discussion).read_text(encoding="utf-8") if Path(args.discussion).exists() else "<p>(TBD)</p>"
    samples = f"{args.iters * 4096 * 24 / 1e6:.0f}M"
    t = (DOCS / "report_template.html").read_text(encoding="utf-8")
    for k, v in {
        "{{YOUTUBE_URL}}": html.escape(args.youtube), "{{GITHUB_URL}}": html.escape(args.github),
        "{{ITERS}}": str(args.iters), "{{CKPT}}": str(args.ckpt), "{{SAMPLES}}": samples, "{{TRAIN_TIME}}": args.train_time,
        "{{TRACKING_TABLE}}": tracking, "{{PUSH_TABLE}}": push, "{{PERCEPTION_BLOCK}}": perception,
        "{{PLAN_EXAMPLE}}": plan_ex, "{{DEMO_TABLE}}": demo_tbl, "{{DISCUSSION}}": disc,
    }.items():
        t = t.replace(k, v)
    html_path = DOCS / "report.html"
    html_path.write_text(t, encoding="utf-8")

    browser = next(b for b in BROWSERS if os.path.exists(b))
    with tempfile.TemporaryDirectory() as prof:
        subprocess.run([browser, "--headless=new", "--disable-gpu", f"--user-data-dir={prof}", "--no-pdf-header-footer",
                        f"--print-to-pdf={args.out}", html_path.as_uri()], check=True, timeout=120)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
