"""Configuration for the omnidirectional, disturbance-robust Go2 locomotion policy.

Starting point: Genesis `examples/locomotion` (fixed 0.5 m/s forward walking).
Extensions in this project:
  * omnidirectional velocity commands (vx, vy, yaw-rate) incl. "stand still" commands
  * random push disturbances + domain randomization (friction, payload, motor strength, obs noise)
  * asymmetric actor-critic (critic sees privileged physics parameters)
  * foot air-time / foot slip / collision rewards for a natural trot that can push objects
"""

JOINT_NAMES = [
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
]

DEFAULT_JOINT_ANGLES = {
    "FL_hip_joint": 0.0, "FR_hip_joint": 0.0, "RL_hip_joint": 0.0, "RR_hip_joint": 0.0,
    "FL_thigh_joint": 0.8, "FR_thigh_joint": 0.8, "RL_thigh_joint": 1.0, "RR_thigh_joint": 1.0,
    "FL_calf_joint": -1.5, "FR_calf_joint": -1.5, "RL_calf_joint": -1.5, "RR_calf_joint": -1.5,
}

FOOT_LINKS = ["FR_calf", "FL_calf", "RR_calf", "RL_calf"]  # feet are merged into calf links by the URDF loader
PENALIZED_CONTACT_LINKS = ["base", "FR_thigh", "FL_thigh", "RR_thigh", "RL_thigh"]


def get_env_cfg():
    return {
        "num_actions": 12,
        "default_joint_angles": DEFAULT_JOINT_ANGLES,
        "joint_names": JOINT_NAMES,
        "foot_links": FOOT_LINKS,
        "penalized_contact_links": PENALIZED_CONTACT_LINKS,
        # PD gains of the low-level joint controller
        "kp": 20.0,
        "kd": 0.5,
        # termination: much looser than the example so that the policy learns to *recover* from pushes
        "termination_if_roll_greater_than": 45.0,  # deg
        "termination_if_pitch_greater_than": 45.0,  # deg
        "termination_if_height_lower_than": 0.12,  # m
        "base_init_pos": [0.0, 0.0, 0.42],
        "base_init_quat": [1.0, 0.0, 0.0, 0.0],
        "episode_length_s": 20.0,
        "resampling_time_s": 5.0,
        "action_scale": 0.25,
        "simulate_action_latency": True,
        "clip_actions": 100.0,
        # ---- robustness / domain randomization ----
        "push_interval_s": 4.0,          # mean interval between random pushes
        "push_max_vel_xy": 1.0,          # m/s velocity impulse added to the base
        "push_max_ang_vel": 0.6,         # rad/s random yaw/roll kick
        "friction_range": [0.4, 1.25],
        "added_mass_range": [-1.0, 3.0],  # kg added to the trunk (payload)
        "motor_strength_range": [0.85, 1.15],  # scales PD stiffness
        "obs_noise": {"ang_vel": 0.2, "gravity": 0.05, "dof_pos": 0.01, "dof_vel": 1.5, "lin_vel": 0.1},
        "curriculum_push_start_iter": 50,  # pushes are enabled after the gait has emerged
    }


def get_obs_cfg():
    return {
        "obs_scales": {"lin_vel": 2.0, "ang_vel": 0.25, "dof_pos": 1.0, "dof_vel": 0.05},
        # actor: 3 lin_vel + 3 ang_vel + 3 gravity + 3 cmd + 12 q + 12 dq + 12 a = 48
        "num_obs": 48,
        # critic extra: friction, added mass, motor strength, contact flags(4), push flag = 8
        "num_privileged_extra": 8,
    }


def get_reward_cfg():
    return {
        "tracking_sigma": 0.25,
        "base_height_target": 0.30,
        "feet_air_time_target": 0.25,
        "reward_scales": {
            "tracking_lin_vel": 1.5,
            "tracking_ang_vel": 0.8,
            "lin_vel_z": -2.0,
            "ang_vel_xy": -0.05,
            "orientation": -2.0,
            "base_height": -30.0,
            "action_rate": -0.01,
            "similar_to_default": -0.05,
            "feet_air_time": 0.8,
            "feet_slip": -0.05,
            "collision": -1.0,
            "stand_still": -0.3,
            "termination": -20.0,
        },
    }


def get_command_cfg():
    return {
        "num_commands": 3,
        "lin_vel_x_range": [-0.6, 1.0],
        "lin_vel_y_range": [-0.5, 0.5],
        "ang_vel_range": [-1.2, 1.2],
        "zero_command_prob": 0.1,
    }


def get_train_cfg(exp_name, max_iterations):
    return {
        "algorithm": {
            "class_name": "PPO",
            "clip_param": 0.2,
            "desired_kl": 0.01,
            "entropy_coef": 0.005,
            "gamma": 0.99,
            "lam": 0.95,
            "learning_rate": 0.001,
            "max_grad_norm": 1.0,
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "schedule": "adaptive",
            "use_clipped_value_loss": True,
            "value_loss_coef": 1.0,
        },
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": [512, 256, 128],
            "activation": "elu",
            "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
        },
        "critic": {"class_name": "MLPModel", "hidden_dims": [512, 256, 128], "activation": "elu"},
        # asymmetric actor-critic: the critic additionally sees privileged simulator state
        "obs_groups": {"actor": ["policy"], "critic": ["policy", "privileged"]},
        "num_steps_per_env": 24,
        "save_interval": 50,
        "run_name": exp_name,
        "logger": "tensorboard",
        "max_iterations": max_iterations,
    }
