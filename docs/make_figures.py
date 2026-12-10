"""Figures for the report: learning curves (tensorboard), demo trajectories, perception overlay."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "fig"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams["font.family"] = ["Meiryo", "Yu Gothic", "MS Gothic", "sans-serif"]

sys.path.insert(0, str(ROOT))
from go2_lang.demo import ARENA, OVERHEAD  # noqa: E402


def learning_curves(exp):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    run_dir = ROOT / "logs" / exp
    ea = EventAccumulator(str(run_dir))
    ea.Reload()
    tags = ea.Tags()["scalars"]

    def series(tag):
        ev = ea.Scalars(tag)
        return np.array([e.step for e in ev]), np.array([e.value for e in ev])

    fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
    want = [
        ("Train/mean_reward", "平均エピソード報酬"),
        ("Episode/rew_tracking_lin_vel", "並進速度追従報酬 (/s)"),
        ("Train/mean_episode_length", "平均エピソード長 [step]"),
    ]
    for a, (tag, title) in zip(ax, want):
        cand = [t for t in tags if t.endswith(tag.split("/")[-1])]
        if not cand:
            continue
        x, y = series(cand[0])
        a.plot(x, y, color="#2b6cb0")
        a.set_title(title, fontsize=11)
        a.set_xlabel("PPO iteration")
        a.grid(alpha=0.3)
        a.axvline(50, color="#c05621", ls="--", lw=1)
    ax[0].text(55, ax[0].get_ylim()[0], "外乱ON", color="#c05621", fontsize=9, va="bottom")
    fig.tight_layout()
    fig.savefig(OUT / "learning_curves.png", dpi=160)
    print("tags:", [t for t in tags][:40])


def trajectories(names):
    fig, axes = plt.subplots(1, len(names), figsize=(4.6 * len(names), 4))
    axes = np.atleast_1d(axes)
    for a, name in zip(axes, names):
        log_p = ROOT / "outputs" / f"{name}_log.json"
        if not log_p.exists():
            continue
        log = json.loads(log_p.read_text(encoding="utf-8"))
        xy = np.array([l["pos"] for l in log])
        for lbl, o in ARENA.items():
            c = o["color"]
            if o["kind"] == "goal":
                a.add_patch(plt.Circle(o["pos"], o["size"] / 2, color=c, alpha=0.35))
            elif o["kind"] == "pillar":
                a.add_patch(plt.Circle(o["pos"], o["size"] / 2, color=c))
            else:
                s = o["size"]
                a.add_patch(plt.Rectangle((o["pos"][0] - s / 2, o["pos"][1] - s / 2), s, s, color=c, alpha=0.5))
        sc = a.scatter(xy[:, 0], xy[:, 1], c=[l["t"] for l in log], s=2, cmap="viridis")
        a.plot(xy[0, 0], xy[0, 1], "k^", ms=8)
        a.set_aspect("equal")
        a.set_xlim(-2.5, 4.5)
        a.set_ylim(-3.0, 3.0)
        a.grid(alpha=0.3)
        a.set_title(name, fontsize=10)
        a.set_xlabel("x [m]")
        a.set_ylabel("y [m]")
        fig.colorbar(sc, ax=a, label="t [s]", shrink=0.75, pad=0.02)
    fig.tight_layout()
    fig.savefig(OUT / "trajectories.png", dpi=160, bbox_inches="tight")


def perception_overlay(name):
    """Draws the VLM points on the overhead image (as returned by Gemini Robotics-ER)."""
    img_p = ROOT / "outputs" / f"{name}_overhead.png"
    rec = sorted((ROOT / "plans").glob("perception_*.json"), key=lambda f: f.stat().st_mtime)
    if not img_p.exists() or not rec:
        return
    img = Image.open(img_p).convert("RGB")
    d = ImageDraw.Draw(img)
    W, H = img.size
    data = json.loads(rec[-1].read_text(encoding="utf-8"))
    txt = data["response"].strip().strip("`").removeprefix("json")
    for it in json.loads(txt):
        y, x = it["point"]
        px, py = x / 1000 * W, y / 1000 * H
        d.ellipse((px - 9, py - 9, px + 9, py + 9), outline=(255, 255, 255), width=3)
        d.text((px + 12, py - 10), it["label"], fill=(255, 255, 255))
    img.save(OUT / "perception.png")


if __name__ == "__main__":
    learning_curves(sys.argv[1] if len(sys.argv) > 1 else "go2-omni")
    trajectories(["s1_circle", "s2_push", "s3_omni"])
    perception_overlay("s1_circle")
