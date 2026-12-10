"""Short clips for the video: (a) learning progress across checkpoints, (b) push-recovery test.

    python -m go2_lang.showcase -e go2-omni --ckpts 0 100 300 999 --final 999
"""

import argparse
import math
import pickle
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner

import genesis as gs

from go2_lang import overlay
from go2_lang.env import Go2CommandEnv

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"


def add_cam(scene):
    return {"chase": scene.add_camera(res=(1280, 720), pos=(-2, -2, 1.5), lookat=(0, 0, 0.3), fov=50, GUI=False)}


def cam_follow(cam, xy, side=True):
    eye = (xy[0] - 0.8, xy[1] - 2.8, 1.3) if side else (xy[0] - 2.8, xy[1] - 1.0, 1.6)
    cam.set_pose(pos=eye, lookat=(xy[0] + 0.3, xy[1], 0.25), up=(0.0, 0.0, 1.0))
    return np.asarray(cam.render(rgb=True)[0])[..., :3].astype(np.uint8)


def get_policy(env, exp, ckpt, train_cfg):
    runner = OnPolicyRunner(env, train_cfg, str(ROOT / "logs" / exp), device=gs.device)
    runner.load(str(ROOT / "logs" / exp / f"model_{ckpt}.pt"))
    return runner.get_inference_policy(device=gs.device)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-e", "--exp-name", default="go2-omni")
    p.add_argument("--ckpts", type=int, nargs="+", required=True)
    p.add_argument("--final", type=int, required=True)
    args = p.parse_args()

    gs.init(backend=gs.gpu, precision="32", logging_level="warning", seed=0)
    with open(ROOT / "logs" / args.exp_name / "cfgs.pkl", "rb") as f:
        env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = pickle.load(f)
    reward_cfg["reward_scales"] = {}
    env = Go2CommandEnv(1, env_cfg, obs_cfg, reward_cfg, command_cfg, randomize=False, add_camera_fn=add_cam)
    env.learning_iteration = -1
    cam = env.cameras["chase"]
    OUT.mkdir(exist_ok=True)
    dev = gs.device

    # (a) learning progress: same command (0.6 m/s forward) for every checkpoint
    frames = []
    for ck in args.ckpts:
        policy = get_policy(env, args.exp_name, ck, train_cfg)
        env.external_cmd = torch.tensor([[0.6, 0.0, 0.0]], device=dev)
        obs = env.reset()
        fallen_at = None
        for k in range(int(4.0 / env.dt)):
            with torch.no_grad():
                obs, *_ = env.step(policy(obs))
            if env.terminated[0] and fallen_at is None:
                fallen_at = k
            if k % 2 == 0:
                fr = cam_follow(cam, env.base_pos[0, :2].cpu().numpy())
                status = "転倒" if fallen_at is not None else f"速度 {float(env.base_lin_vel[0, 0]):+.2f} m/s (指令 0.60)"
                frames.append(overlay.caption(fr, f"学習の進み具合: PPO iteration {ck}", status, speed_note="x2"))
            if fallen_at is not None and k - fallen_at > 40:
                break
    imageio.mimsave(OUT / "progress.mp4", frames, fps=50, quality=8, macro_block_size=8)

    # (b) push recovery with the final policy: trot forward, kicked from the side every 1.5 s
    policy = get_policy(env, args.exp_name, args.final, train_cfg)
    env.external_cmd = torch.tensor([[0.5, 0.0, 0.0]], device=dev)
    obs = env.reset()
    pushes = {1.5: (0.0, 1.6), 3.0: (0.0, -1.8), 4.5: (-1.4, 1.2), 6.0: (1.5, -1.5), 7.5: (0.0, 2.0)}
    frames, msg, ttl, survived = [], "", 0, True
    for k in range(int(9.0 / env.dt)):
        t = round(k * env.dt, 2)
        if t in pushes:
            vx, vy = pushes[t]
            vel = env.robot.get_dofs_velocity(dofs_idx_local=[0, 1, 2, 3, 4, 5])
            vel[:, 0] += vx
            vel[:, 1] += vy
            env.robot.set_dofs_velocity(vel, dofs_idx_local=[0, 1, 2, 3, 4, 5])
            msg, ttl = f"外乱: 胴体に {math.hypot(vx, vy):.1f} m/s の速度インパルス", 40
        with torch.no_grad():
            obs, *_ = env.step(policy(obs))
        survived &= not bool(env.terminated[0])
        ttl = max(0, ttl - 1)
        if k % 2 == 0:
            fr = cam_follow(cam, env.base_pos[0, :2].cpu().numpy(), side=False)
            frames.append(overlay.caption(fr, "外乱耐性テスト: 歩行中に横から押される", msg if ttl else "ドメインランダム化 + 学習中の外乱で頑健化", speed_note="x2"))
    imageio.mimsave(OUT / "push.mp4", frames, fps=50, quality=8, macro_block_size=8)
    print("push clip survived:", survived)


if __name__ == "__main__":
    main()
