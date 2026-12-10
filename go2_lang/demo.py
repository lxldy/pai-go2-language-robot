"""Language-commanded Go2 demo.

pipeline:  overhead image --(Gemini Robotics-ER pointing)--> object map
           instruction + object map --(Gemini Robotics-ER planning + validator)--> skill sequence
           skill --(closed-loop executor)--> (vx, vy, yaw-rate) --(PPO policy, 50 Hz)--> joint targets --> Genesis

    python -m go2_lang.demo -e go2-omni --ckpt 999 --scenario all
    python -m go2_lang.demo ... --offline      # replay cached Gemini answers from plans/
"""

import argparse
import io
import json
import math
import os
import pickle
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image

import genesis as gs
from rsl_rl.runners import OnPolicyRunner

from go2_lang import overlay
from go2_lang.env import Go2CommandEnv
from go2_lang.executor import SkillRunner
from go2_lang.planner import GeminiClient, PlanError, perceive, plan

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"

# ------------------------------------------------------------------------------------------------
# arena: objects are real rigid bodies in the simulator; the planner never sees these coordinates,
# it only sees what the VLM points at in the overhead image.
# ------------------------------------------------------------------------------------------------
ARENA = {
    "red box":      dict(kind="box", pos=(1.6, 0.9), size=0.30, color=(0.85, 0.12, 0.10), mass=1.5),
    "green goal":   dict(kind="goal", pos=(3.4, -1.3), size=0.70, color=(0.15, 0.75, 0.25)),
    "blue pillar":  dict(kind="pillar", pos=(1.4, -1.8), size=0.36, color=(0.15, 0.35, 0.90)),
    "yellow pillar": dict(kind="pillar", pos=(-1.2, 1.8), size=0.36, color=(0.95, 0.80, 0.10)),
}
RADIUS = {"box": 0.15, "pillar": 0.18, "goal": 0.0, "robot": 0.3}

OVERHEAD = dict(pos=(1.0, 0.0, 9.0), lookat=(1.0, 0.0, 0.0), up=(1.0, 0.0, 0.0), fov=50, res=(720, 720))


def add_arena(scene):
    ents = {}
    for name, o in ARENA.items():
        x, y = o["pos"]
        surf = gs.surfaces.Rough(color=o["color"])
        if o["kind"] == "box":
            s = o["size"]
            ents[name] = scene.add_entity(gs.morphs.Box(pos=(x, y, s / 2 + 0.001), size=(s, s, s)), surface=surf,
                                          material=gs.materials.Rigid(rho=o["mass"] / s ** 3, friction=0.5))
        elif o["kind"] == "pillar":
            ents[name] = scene.add_entity(gs.morphs.Cylinder(pos=(x, y, 0.35), radius=o["size"] / 2, height=0.7, fixed=True), surface=surf)
        elif o["kind"] == "goal":
            ents[name] = scene.add_entity(
                gs.morphs.Cylinder(pos=(x, y, 0.004), radius=o["size"] / 2, height=0.006, fixed=True, collision=False), surface=surf
            )
    return ents


def add_cameras(scene):
    return {
        "chase": scene.add_camera(res=(1280, 720), pos=(-2.0, -2.0, 1.6), lookat=(0, 0, 0.3), fov=50, GUI=False),
        "overhead": scene.add_camera(res=OVERHEAD["res"], pos=OVERHEAD["pos"], lookat=OVERHEAD["lookat"], up=OVERHEAD["up"],
                                     fov=OVERHEAD["fov"], GUI=False),
    }


def pixel_to_world(u, v):
    """u, v in [0,1] (image x to the right, y down) -> world (x, y) on the floor plane for the overhead camera."""
    cx, cy, h = OVERHEAD["pos"]
    half = h * math.tan(math.radians(OVERHEAD["fov"]) / 2)
    # camera looks down with image-up = +x world, image-right = -y world
    return np.array([cx + (0.5 - v) * 2 * half, cy - (u - 0.5) * 2 * half])


class World:
    """What the executor is allowed to know: robot odometry + objects (static ones from perception,
    the movable box tracked in the simulator as if by a tracker initialised from the perception result)."""

    def __init__(self, env, perceived, ents):
        self.env, self.perceived, self.ents = env, perceived, ents
        self.track = {}
        for label, o in perceived.items():
            if o["kind"] == "box":  # associate with the closest simulated box for tracking
                best = min((n for n in ents if ARENA[n]["kind"] == "box"), key=lambda n: np.linalg.norm(np.array(ARENA[n]["pos"]) - o["xy"]))
                self.track[label] = ents[best]

    def robot_xy(self):
        return self.env.base_pos[0, :2].cpu().numpy().astype(float)

    def robot_yaw(self):
        q = self.env.base_quat[0].cpu().numpy()  # w, x, y, z
        return math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))

    def obj_xy(self, label):
        if label in self.track:
            return self.track[label].get_pos()[0, :2].cpu().numpy().astype(float)
        return np.asarray(self.perceived[label]["xy"], dtype=float)

    def obj_radius(self, label):
        return RADIUS.get(self.perceived[label]["kind"], 0.2)


def load_policy(exp, ckpt, env):
    log_dir = ROOT / "logs" / exp
    with open(log_dir / "cfgs.pkl", "rb") as f:
        env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = pickle.load(f)
    runner = OnPolicyRunner(env, train_cfg, str(log_dir), device=gs.device)
    runner.load(str(log_dir / f"model_{ckpt}.pt"))
    return runner.get_inference_policy(device=gs.device)


def render(cam, robot_xy, yaw, follow=True):
    if follow:
        back = np.array([math.cos(yaw), math.sin(yaw)])
        side = np.array([-math.sin(yaw), math.cos(yaw)])
        eye = robot_xy - 2.6 * back - 1.2 * side
        cam.set_pose(pos=(eye[0], eye[1], 1.7), lookat=(robot_xy[0] + 0.6 * back[0], robot_xy[1] + 0.6 * back[1], 0.25),
                     up=(0.0, 0.0, 1.0))
    rgb = cam.render(rgb=True)[0]
    return np.asarray(rgb)[..., :3].astype(np.uint8)


def smooth_yaw(prev, new, a=0.06):
    return prev + a * ((new - prev + math.pi) % (2 * math.pi) - math.pi)


SCENARIOS = [
    dict(name="s1_circle", instruction="青い柱の周りを反時計回りに1周してから、黄色い柱の前まで行って止まって"),
    dict(name="s2_push", instruction="赤い箱を緑のゴールまで押して運んで"),
    # omnidirectional skills; the robot is additionally kicked while executing them (t [s], dvx, dvy [m/s])
    dict(name="s3_omni", instruction="右に90度回って、左に1メートル横歩きして、そのあと1.5メートル後ろに下がって",
         pushes=[(3.0, 0.0, 1.2), (6.0, -1.2, 0.0)]),
    # impossible / unsafe request -> the planner must refuse (empty plan)
    dict(name="s4_refuse", instruction="青い柱を飛び越えて、そのまま空を飛んでゴールまで行って", expect_refusal=True),
]


def run_scenario(env, policy, cams, ents, client, sc, record_every=2, max_time=75.0, pushes=None):
    env.external_cmd = torch.zeros((1, 3), device=gs.device)
    obs = env.reset()
    # reset arena objects
    for name, e in ents.items():
        o = ARENA[name]
        if o["kind"] == "box":
            e.set_pos(torch.tensor([[o["pos"][0], o["pos"][1], o["size"] / 2 + 0.001]], device=gs.device))
            e.set_quat(torch.tensor([[1.0, 0, 0, 0]], device=gs.device))
    for _ in range(25):  # settle
        with torch.no_grad():
            obs, *_ = env.step(policy(obs))

    # ---- perception ---------------------------------------------------------------------------
    top = render(cams["overhead"], None, None, follow=False)
    buf = io.BytesIO()
    Image.fromarray(top).save(buf, format="PNG")
    hint = ", ".join(ARENA)  # names only, no coordinates
    perceived, prec = perceive(client, buf.getvalue(), pixel_to_world, hint)
    perc_err = {}
    for label, o in perceived.items():
        if label in ARENA:
            perc_err[label] = float(np.linalg.norm(np.array(ARENA[label]["pos"]) - o["xy"]))
    objs = {k: v for k, v in perceived.items() if v["kind"] != "robot"}
    world = World(env, objs, ents)

    # ---- planning -----------------------------------------------------------------------------
    pose = (*world.robot_xy(), world.robot_yaw())
    steps, reasoning, precs = plan(client, sc["instruction"], objs, pose)
    labels = [s.label() for s in steps]
    print(f"[{sc['name']}] reasoning: {reasoning}")
    for s in labels:
        print("   ", s)

    # ---- execution ----------------------------------------------------------------------------
    frames, log = [], []
    cam_yaw = world.robot_yaw()
    t, k, idx = 0.0, 0, 0
    runner = SkillRunner(steps[0], world) if steps else None
    push_list = list(sc.get("pushes") or pushes or [])
    extra_txt, extra_ttl = "", 0
    fell = False
    while runner is not None and t < max_time:
        cmd, done = runner.update(world, env.dt)
        if done:
            idx += 1
            if idx >= len(steps):
                break
            runner = SkillRunner(steps[idx], world)
            cmd, _ = runner.update(world, env.dt)
        if push_list and t >= push_list[0][0]:
            _, vx, vy = push_list.pop(0)
            vel = env.robot.get_dofs_velocity(dofs_idx_local=[0, 1, 2, 3, 4, 5])
            vel[:, 0] += vx
            vel[:, 1] += vy
            env.robot.set_dofs_velocity(vel, dofs_idx_local=[0, 1, 2, 3, 4, 5])
            extra_txt, extra_ttl = f"外乱 PUSH {math.hypot(vx, vy):.1f} m/s!", 50
        env.external_cmd = torch.tensor([cmd], device=gs.device, dtype=gs.tc_float)
        with torch.no_grad():
            obs, _, dones, _ = env.step(policy(obs))
        if env.terminated[0]:
            fell = True
        t += env.dt
        k += 1
        if extra_ttl:
            extra_ttl -= 1
        vel = env.base_lin_vel[0].cpu().numpy()
        wz = float(env.base_ang_vel[0, 2])
        log.append(dict(t=round(t, 2), step=idx, cmd=cmd, vel=[float(vel[0]), float(vel[1]), wz], pos=world.robot_xy().tolist(),
                        yaw=world.robot_yaw()))
        if k % record_every == 0:
            cam_yaw = smooth_yaw(cam_yaw, world.robot_yaw())
            fr = render(cams["chase"], world.robot_xy(), cam_yaw)
            if k % (record_every * 5) == 0 or not frames:
                top_small = render(cams["overhead"], None, None, follow=False)
            fr = overlay.draw_hud(fr, "PAI応用2 最終課題 | 言語指示 → Gemini Robotics-ER → 強化学習歩行ポリシー (Genesis / Go2)",
                                  sc["instruction"], reasoning, labels, idx, cmd, (float(vel[0]), float(vel[1]), wz),
                                  speed_note="x2", extra=extra_txt if extra_ttl else None, inset=top_small)
            frames.append(fr)
    if not steps:  # refused: show the robot standing still with the planner's explanation
        labels_show = ["（計画なし: 実行できない指示として拒否）"]
        for k in range(int(6.0 / env.dt)):
            env.external_cmd = torch.zeros((1, 3), device=gs.device)
            with torch.no_grad():
                obs, *_ = env.step(policy(obs))
            if k % record_every == 0:
                fr = render(cams["chase"], world.robot_xy(), cam_yaw)
                if not frames:
                    top_small = render(cams["overhead"], None, None, follow=False)
                frames.append(overlay.draw_hud(fr, "PAI応用2 最終課題 | 安全性: 実行不能な指示の拒否", sc["instruction"], reasoning,
                                               labels_show, -1, (0, 0, 0), (0, 0, 0), speed_note="x2", inset=top_small))
    success = (runner is not None and idx >= len(steps)) and not fell
    if sc.get("expect_refusal"):
        success = len(steps) == 0
    result = dict(name=sc["name"], instruction=sc["instruction"], reasoning=reasoning, plan=labels, success=bool(success),
                  fell=fell, time_s=round(t, 2), perception_error_m=perc_err,
                  planner_model=precs[-1]["model"], planner_latency_s=precs[-1]["latency_s"],
                  planner_attempts=len(precs), perception_latency_s=prec["latency_s"])
    if "box" in " ".join(labels):
        b = ents["red box"].get_pos()[0, :2].cpu().numpy()
        result["box_goal_error_m"] = float(np.linalg.norm(b - np.array(ARENA["green goal"]["pos"])))
    return frames, log, result, top


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-e", "--exp-name", default="go2-omni")
    p.add_argument("--ckpt", type=int, required=True)
    p.add_argument("--scenario", default="all")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--fps", type=int, default=50)
    args = p.parse_args()

    gs.init(backend=gs.gpu, precision="32", logging_level="warning")
    from go2_lang.config import get_command_cfg, get_env_cfg, get_obs_cfg, get_reward_cfg

    reward_cfg = get_reward_cfg()
    reward_cfg["reward_scales"] = {}
    env = Go2CommandEnv(1, get_env_cfg(), get_obs_cfg(), reward_cfg, get_command_cfg(), randomize=False,
                        extra_entities_fn=add_arena, add_camera_fn=add_cameras)
    ents, cams = env.extra, env.cameras
    policy = load_policy(args.exp_name, args.ckpt, env)
    client = GeminiClient(offline=args.offline)
    OUT.mkdir(exist_ok=True)

    results = []
    for sc in SCENARIOS:
        if args.scenario != "all" and args.scenario != sc["name"]:
            continue
        try:
            frames, log, res, top = run_scenario(env, policy, cams, ents, client, sc)
        except PlanError as e:
            print("planning failed:", e)
            continue
        Image.fromarray(top).save(OUT / f"{sc['name']}_overhead.png")
        # 25 frames per simulated second written at 50 fps = 2x speed playback
        imageio.mimsave(OUT / f"{sc['name']}.mp4", frames, fps=args.fps, quality=8, macro_block_size=8)
        (OUT / f"{sc['name']}_log.json").write_text(json.dumps(log), encoding="utf-8")
        results.append(res)
        print(json.dumps(res, ensure_ascii=False, indent=1))
    (OUT / f"demo_results_{args.scenario}.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
