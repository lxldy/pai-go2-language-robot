"""Quantitative evaluation of a trained policy (batched, headless).

  1) command-tracking error over a grid of (vx, vy, wz) commands
  2) push-recovery: fall rate vs. impulse magnitude while trotting at 0.5 m/s
  3) payload / friction sweep

    python -m go2_lang.evaluate -e go2-omni --ckpt 999
"""

import argparse
import json
import math
import pickle
from pathlib import Path

import torch
from rsl_rl.runners import OnPolicyRunner

import genesis as gs

from go2_lang.env import Go2CommandEnv

ROOT = Path(__file__).resolve().parent.parent


def make_env(exp, n, randomize):
    with open(ROOT / "logs" / exp / "cfgs.pkl", "rb") as f:
        env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = pickle.load(f)
    reward_cfg["reward_scales"] = {}
    env = Go2CommandEnv(n, env_cfg, obs_cfg, reward_cfg, command_cfg, randomize=randomize)
    env.learning_iteration = -1  # disable the training-time random pushes; we apply our own
    return env, train_cfg


def load(env, exp, ckpt, train_cfg):
    runner = OnPolicyRunner(env, train_cfg, str(ROOT / "logs" / exp), device=gs.device)
    runner.load(str(ROOT / "logs" / exp / f"model_{ckpt}.pt"))
    return runner.get_inference_policy(device=gs.device)


def rollout(env, policy, cmds, seconds, push_at=None, push_vel=None, warmup=1.0):
    env.external_cmd = cmds
    obs = env.reset()
    n = env.num_envs
    fell = torch.zeros(n, dtype=torch.bool, device=gs.device)
    err_lin = torch.zeros(n, device=gs.device)
    err_ang = torch.zeros(n, device=gs.device)
    cnt = 0
    steps = int(seconds / env.dt)
    for k in range(steps):
        t = k * env.dt
        if push_at is not None and abs(t - push_at) < 1e-6:
            vel = env.robot.get_dofs_velocity(dofs_idx_local=[0, 1, 2, 3, 4, 5])
            vel[:, 0:2] += push_vel
            env.robot.set_dofs_velocity(vel, dofs_idx_local=[0, 1, 2, 3, 4, 5])
        with torch.no_grad():
            obs, *_ = env.step(policy(obs))
        fell |= env.terminated
        if t > warmup:
            # world-frame-free tracking error in the body frame (what the policy is commanded in)
            err_lin += torch.norm(env.base_lin_vel[:, :2] - cmds[:, :2], dim=1)
            err_ang += torch.abs(env.base_ang_vel[:, 2] - cmds[:, 2])
            cnt += 1
    return fell, err_lin / cnt, err_ang / cnt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-e", "--exp-name", default="go2-omni")
    p.add_argument("--ckpt", type=int, required=True)
    p.add_argument("-n", "--num-envs", type=int, default=512)
    p.add_argument("--tag", default="")
    p.add_argument("--nominal", action="store_true", help="nominal physics, no observation noise (pushes still applied)")
    args = p.parse_args()
    if args.nominal and not args.tag:
        args.tag = "_nominal"
    gs.init(backend=gs.gpu, precision="32", logging_level="warning", seed=0)
    env, train_cfg = make_env(args.exp_name, args.num_envs, randomize=not args.nominal)
    policy = load(env, args.exp_name, args.ckpt, train_cfg)
    n = args.num_envs
    dev = gs.device
    res = {"exp": args.exp_name, "ckpt": args.ckpt, "conditions": "nominal" if args.nominal else "randomized"}

    # 1) tracking over a command grid
    grid = {
        "forward 0.5": (0.5, 0, 0), "forward 1.0": (1.0, 0, 0), "backward 0.5": (-0.5, 0, 0),
        "lateral 0.4": (0, 0.4, 0), "turn 1.0": (0, 0, 1.0), "arc 0.6/0.6": (0.6, 0, 0.6), "stand": (0, 0, 0),
    }
    res["tracking"] = {}
    for name, c in grid.items():
        cmds = torch.tensor([c], device=dev, dtype=gs.tc_float).repeat(n, 1)
        fell, el, ea = rollout(env, policy, cmds, 6.0)
        res["tracking"][name] = dict(lin_err=float(el.mean()), ang_err=float(ea.mean()), fall_rate=float(fell.float().mean()))
        print(name, res["tracking"][name])

    # 2) push recovery while trotting forward at 0.5 m/s
    res["push"] = {}
    for mag in (0.5, 1.0, 1.5, 2.0, 2.5):
        ang = torch.rand(n, device=dev) * 2 * math.pi
        pv = torch.stack((torch.cos(ang), torch.sin(ang)), dim=1) * mag
        cmds = torch.tensor([[0.5, 0, 0]], device=dev, dtype=gs.tc_float).repeat(n, 1)
        fell, _, _ = rollout(env, policy, cmds, 5.0, push_at=2.0, push_vel=pv)
        res["push"][str(mag)] = float(1.0 - fell.float().mean())
        print("push", mag, "survival", res["push"][str(mag)])

    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    (out / f"eval_{args.exp_name}_{args.ckpt}{args.tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
