"""PPO training of the omnidirectional, push-robust Go2 policy (rsl_rl + Genesis).

    python -m go2_lang.train -e go2-omni -B 4096 --max-iterations 1000
"""

import argparse
import os
import pickle
import shutil

from rsl_rl.runners import OnPolicyRunner

import genesis as gs

from go2_lang.config import get_command_cfg, get_env_cfg, get_obs_cfg, get_reward_cfg, get_train_cfg
from go2_lang.env import Go2CommandEnv


def curriculum_callback(runner, it, loss_dict, stats_dict):
    """Keeps env.learning_iteration in sync so that pushes are enabled after the gait has emerged."""
    runner.env.learning_iteration = it + 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-e", "--exp-name", default="go2-omni")
    p.add_argument("-B", "--num-envs", type=int, default=4096)
    p.add_argument("--max-iterations", type=int, default=1000)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--no-robust", action="store_true", help="ablation: no pushes / external forces / randomisation")
    args = p.parse_args()

    log_dir = os.path.join("logs", args.exp_name)
    shutil.rmtree(log_dir, ignore_errors=True)
    os.makedirs(log_dir, exist_ok=True)
    env_cfg, obs_cfg, reward_cfg, command_cfg = get_env_cfg(), get_obs_cfg(), get_reward_cfg(), get_command_cfg()
    train_cfg = get_train_cfg(args.exp_name, args.max_iterations)
    with open(os.path.join(log_dir, "cfgs.pkl"), "wb") as f:
        pickle.dump([env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg], f)

    gs.init(backend=gs.gpu, precision="32", logging_level="warning", seed=args.seed, performance_mode=True)
    env = Go2CommandEnv(args.num_envs, env_cfg, obs_cfg, reward_cfg, command_cfg, randomize=not args.no_robust)
    runner = OnPolicyRunner(env, train_cfg, log_dir, device=gs.device)
    runner.iteration_callbacks.append(curriculum_callback)
    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)


if __name__ == "__main__":
    main()
