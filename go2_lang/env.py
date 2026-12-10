"""Omnidirectional, disturbance-robust Go2 locomotion environment for Genesis.

Based on the structure of Genesis' `examples/locomotion/go2_env.py`, extended with:
  * omnidirectional command sampling incl. zero-velocity commands
  * random push impulses and sustained external forces on the trunk (curriculum)
  * domain randomisation: ground friction, trunk payload, motor strength, observation noise
  * privileged critic observations (asymmetric actor-critic)
  * contact-based rewards (foot air time, foot slip, undesired body collisions, termination)
"""

import math

import torch
from tensordict import TensorDict

import genesis as gs
from genesis.utils.geom import inv_quat, quat_to_xyz, transform_by_quat, transform_quat_by_quat


def rand_uniform(lo, hi, shape):
    return (hi - lo) * torch.rand(shape, dtype=gs.tc_float, device=gs.device) + lo


class Go2CommandEnv:
    def __init__(self, num_envs, env_cfg, obs_cfg, reward_cfg, command_cfg, show_viewer=False,
                 randomize=True, extra_entities_fn=None, add_camera_fn=None):
        self.num_envs = num_envs
        self.cfg = env_cfg
        self.obs_cfg = obs_cfg
        self.reward_cfg = reward_cfg
        self.command_cfg = command_cfg
        self.num_actions = env_cfg["num_actions"]
        self.num_commands = command_cfg["num_commands"]
        self.device = gs.device
        self.randomize = randomize
        self.dt = 0.02
        self.max_episode_length = math.ceil(env_cfg["episode_length_s"] / self.dt)
        self.obs_scales = obs_cfg["obs_scales"]
        self.reward_scales = dict(reward_cfg["reward_scales"])
        self.learning_iteration = 0  # updated by the training script (push curriculum)

        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.dt, substeps=2),
            rigid_options=gs.options.RigidOptions(
                enable_self_collision=False, max_collision_pairs=40 if extra_entities_fn else 20, tolerance=1e-5,
                # per-environment physical parameters for domain randomisation
                batch_links_info=randomize, batch_dofs_info=randomize,
            ),
            vis_options=gs.options.VisOptions(rendered_envs_idx=[0], shadow=True, plane_reflection=False),
            viewer_options=gs.options.ViewerOptions(camera_pos=(2.0, 0.0, 2.5), camera_lookat=(0.0, 0.0, 0.5), camera_fov=40),
            show_viewer=show_viewer,
        )
        self.scene.add_entity(gs.morphs.URDF(file="urdf/plane/plane.urdf", fixed=True))
        self.robot = self.scene.add_entity(
            gs.morphs.URDF(file="urdf/go2/urdf/go2.urdf", pos=env_cfg["base_init_pos"], quat=env_cfg["base_init_quat"])
        )
        self.extra = extra_entities_fn(self.scene) if extra_entities_fn else {}
        self.cameras = add_camera_fn(self.scene) if add_camera_fn else {}
        self.scene.build(n_envs=num_envs)

        # ---- indices -------------------------------------------------------------------------
        self.motors_dof_idx = torch.tensor(
            [self.robot.get_joint(n).dof_start for n in env_cfg["joint_names"]], dtype=gs.tc_int, device=gs.device
        )
        self.actions_dof_idx = torch.argsort(self.motors_dof_idx)
        self.feet_link_idx = torch.tensor(
            [self.robot.get_link(n).idx_local for n in env_cfg["foot_links"]], dtype=gs.tc_int, device=gs.device
        )
        self.penalized_link_idx = torch.tensor(
            [self.robot.get_link(n).idx_local for n in env_cfg["penalized_contact_links"]], dtype=gs.tc_int, device=gs.device
        )
        self.base_link_idx_global = self.robot.get_link("base").idx
        self.base_link_idx_local = self.robot.get_link("base").idx_local
        self.base_mass_nominal = float(self.robot.get_links_mass([self.base_link_idx_local])[..., 0].flatten()[0])

        self.robot.set_dofs_kp([env_cfg["kp"]] * self.num_actions, self.motors_dof_idx)
        self.robot.set_dofs_kv([env_cfg["kd"]] * self.num_actions, self.motors_dof_idx)

        # ---- constant tensors ----------------------------------------------------------------
        self.global_gravity = torch.tensor([0.0, 0.0, -1.0], dtype=gs.tc_float, device=gs.device)
        self.init_base_pos = torch.tensor(env_cfg["base_init_pos"], dtype=gs.tc_float, device=gs.device)
        self.init_base_quat = torch.tensor(env_cfg["base_init_quat"], dtype=gs.tc_float, device=gs.device)
        self.inv_base_init_quat = inv_quat(self.init_base_quat)
        self.default_dof_pos = torch.tensor(
            [env_cfg["default_joint_angles"][n] for n in env_cfg["joint_names"]], dtype=gs.tc_float, device=gs.device
        )
        self.init_dof_pos_urdf_order = torch.tensor(
            [env_cfg["default_joint_angles"][j.name] for j in self.robot.joints[1:]], dtype=gs.tc_float, device=gs.device
        )
        self.init_qpos = torch.cat((self.init_base_pos, self.init_base_quat, self.init_dof_pos_urdf_order))
        self.commands_scale = torch.tensor(
            [self.obs_scales["lin_vel"], self.obs_scales["lin_vel"], self.obs_scales["ang_vel"]], dtype=gs.tc_float, device=gs.device
        )
        lo = [command_cfg["lin_vel_x_range"][0], command_cfg["lin_vel_y_range"][0], command_cfg["ang_vel_range"][0]]
        hi = [command_cfg["lin_vel_x_range"][1], command_cfg["lin_vel_y_range"][1], command_cfg["ang_vel_range"][1]]
        self.cmd_lo = torch.tensor(lo, dtype=gs.tc_float, device=gs.device)
        self.cmd_hi = torch.tensor(hi, dtype=gs.tc_float, device=gs.device)

        # ---- buffers -------------------------------------------------------------------------
        N, A = num_envs, self.num_actions
        f = dict(dtype=gs.tc_float, device=gs.device)
        self.base_pos = torch.zeros((N, 3), **f)
        self.base_quat = torch.zeros((N, 4), **f)
        self.base_euler = torch.zeros((N, 3), **f)
        self.base_lin_vel = torch.zeros((N, 3), **f)
        self.base_ang_vel = torch.zeros((N, 3), **f)
        self.projected_gravity = torch.zeros((N, 3), **f)
        self.commands = torch.zeros((N, 3), **f)
        self.actions = torch.zeros((N, A), **f)
        self.last_actions = torch.zeros((N, A), **f)
        self.dof_pos = torch.zeros((N, A), **f)
        self.dof_vel = torch.zeros((N, A), **f)
        self.feet_air_time = torch.zeros((N, 4), **f)
        self.last_contacts = torch.zeros((N, 4), dtype=torch.bool, device=gs.device)
        self.contacts = torch.zeros((N, 4), dtype=torch.bool, device=gs.device)
        self.rew_buf = torch.zeros((N,), **f)
        self.reset_buf = torch.ones((N,), dtype=torch.bool, device=gs.device)
        self.terminated = torch.zeros((N,), dtype=torch.bool, device=gs.device)
        self.episode_length_buf = torch.zeros((N,), dtype=gs.tc_int, device=gs.device)
        # domain randomisation state
        self.friction = torch.ones((N, 1), **f)
        self.added_mass = torch.zeros((N, 1), **f)
        self.motor_strength = torch.ones((N, 1), **f)
        self.push_timer = torch.zeros((N,), **f)
        self.ext_force = torch.zeros((N, 3), **f)
        self.ext_force_timer = torch.zeros((N,), **f)
        self.pushed_recently = torch.zeros((N, 1), **f)
        self.external_cmd = None  # set by demo scripts to override the command sampler

        self.extras = {"observations": {}}
        self.reward_functions, self.episode_sums = {}, {}
        for name in list(self.reward_scales):
            self.reward_scales[name] *= self.dt
            self.reward_functions[name] = getattr(self, "_reward_" + name)
            self.episode_sums[name] = torch.zeros((N,), **f)
        self.reset()

    # =========================================================================================
    def _resample_commands(self, mask):
        new = rand_uniform(self.cmd_lo, self.cmd_hi, (self.num_envs, 3))
        zero = torch.rand((self.num_envs, 1), device=gs.device) < self.command_cfg["zero_command_prob"]
        new = torch.where(zero, torch.zeros_like(new), new)
        # small commands are treated as zero so that "stand still" is unambiguous
        new[:, :2] *= (torch.norm(new[:, :2], dim=1, keepdim=True) > 0.15)
        torch.where(mask[:, None], new, self.commands, out=self.commands)

    def _apply_disturbances(self):
        if not self.randomize or self.learning_iteration < self.cfg["curriculum_push_start_iter"]:
            self.pushed_recently.zero_()
            return
        N = self.num_envs
        # 1) impulsive pushes: add a random velocity to the trunk
        self.push_timer -= self.dt
        push = self.push_timer <= 0
        if push.any():
            idx = push.nonzero(as_tuple=False).flatten()
            vel = self.robot.get_dofs_velocity(dofs_idx_local=[0, 1, 2, 3, 4, 5], envs_idx=idx)
            m = self.cfg["push_max_vel_xy"]
            vel[:, 0:2] += rand_uniform(-m, m, (len(idx), 2))
            vel[:, 5] += rand_uniform(-self.cfg["push_max_ang_vel"], self.cfg["push_max_ang_vel"], (len(idx),))
            self.robot.set_dofs_velocity(vel, dofs_idx_local=[0, 1, 2, 3, 4, 5], envs_idx=idx)
            self.push_timer[idx] = rand_uniform(0.5, 1.5, (len(idx),)) * self.cfg["push_interval_s"]
            self.pushed_recently[idx] = 1.0
        self.pushed_recently *= 0.98
        # 2) sustained external forces (like leaning on an object), 0-30 N for 1-3 s
        self.ext_force_timer -= self.dt
        renew = self.ext_force_timer <= 0
        if renew.any():
            idx = renew.nonzero(as_tuple=False).flatten()
            on = (torch.rand(len(idx), device=gs.device) < 0.5).float()[:, None]
            f = rand_uniform(-30.0, 30.0, (len(idx), 3)) * on
            f[:, 2] *= 0.3
            self.ext_force[idx] = f
            self.ext_force_timer[idx] = rand_uniform(1.0, 3.0, (len(idx),))
        self.robot.apply_links_external_wrench(force=self.ext_force[:, None, :], links_idx_local=[self.base_link_idx_local])

    def step(self, actions):
        self.actions = torch.clip(actions, -self.cfg["clip_actions"], self.cfg["clip_actions"])
        exec_actions = self.last_actions if self.cfg["simulate_action_latency"] else self.actions
        target = exec_actions * self.cfg["action_scale"] + self.default_dof_pos
        self.robot.control_dofs_position(target[:, self.actions_dof_idx], slice(6, 18))
        self._apply_disturbances()
        self.scene.step()

        self.episode_length_buf += 1
        self._refresh_state()

        self.rew_buf.zero_()
        for name, fn in self.reward_functions.items():
            r = fn() * self.reward_scales[name]
            self.rew_buf += r
            self.episode_sums[name] += r

        if self.external_cmd is None:
            self._resample_commands(self.episode_length_buf % int(self.cfg["resampling_time_s"] / self.dt) == 0)
        else:
            self.commands[:] = self.external_cmd

        timeout = self.episode_length_buf > self.max_episode_length
        self.terminated = torch.abs(self.base_euler[:, 1]) > self.cfg["termination_if_pitch_greater_than"]
        self.terminated |= torch.abs(self.base_euler[:, 0]) > self.cfg["termination_if_roll_greater_than"]
        self.terminated |= self.base_pos[:, 2] < self.cfg["termination_if_height_lower_than"]
        self.terminated |= self.scene.get_error_envs_mask()
        # termination penalty is computed after termination is known
        if "termination" in self.reward_scales:
            r = self.terminated.float() * self.reward_scales["termination"]
            self.rew_buf += r
            self.episode_sums["termination"] += r
        self.reset_buf = timeout | self.terminated
        self.extras["time_outs"] = timeout.to(gs.tc_float)
        if self.external_cmd is None:
            self._reset_idx(self.reset_buf)
        self._update_observation()
        self.last_actions.copy_(self.actions)
        return self.get_observations(), self.rew_buf, self.reset_buf, self.extras

    def _refresh_state(self):
        self.base_pos = self.robot.get_pos()
        self.base_quat = self.robot.get_quat()
        self.base_euler = quat_to_xyz(transform_quat_by_quat(self.inv_base_init_quat, self.base_quat), rpy=True, degrees=True)
        inv_q = inv_quat(self.base_quat)
        self.base_lin_vel = transform_by_quat(self.robot.get_vel(), inv_q)
        self.base_ang_vel = transform_by_quat(self.robot.get_ang(), inv_q)
        self.projected_gravity = transform_by_quat(self.global_gravity, inv_q)
        self.dof_pos = self.robot.get_dofs_position(self.motors_dof_idx)
        self.dof_vel = self.robot.get_dofs_velocity(self.motors_dof_idx)
        cf = self.robot.get_links_net_contact_force()
        if cf is None:  # not available right after a state reset, until the next physics step
            cf = torch.zeros((self.num_envs, self.robot.n_links, 3), dtype=gs.tc_float, device=gs.device)
        self.link_contact_force = cf
        self.contacts = cf[:, self.feet_link_idx, 2] > 1.0
        self.feet_vel = self.robot.get_links_vel()[:, self.feet_link_idx, :]

    # =========================================================================================
    def _randomize(self, idx):
        if not self.randomize or len(idx) == 0:
            return
        n = len(idx)
        fr = rand_uniform(*self.cfg["friction_range"], (n, 1))
        self.friction[idx] = fr
        self.robot.set_friction_ratio(fr.repeat(1, self.robot.n_links), torch.arange(self.robot.n_links, device=gs.device), envs_idx=idx)
        am = rand_uniform(*self.cfg["added_mass_range"], (n, 1))
        self.added_mass[idx] = am
        self.scene.sim.rigid_solver.set_links_mass(am + self.base_mass_nominal, [self.base_link_idx_global], envs_idx=idx)
        ms = rand_uniform(*self.cfg["motor_strength_range"], (n, 1))
        self.motor_strength[idx] = ms
        kp = (ms * self.cfg["kp"]).repeat(1, self.num_actions)
        self.robot.set_dofs_kp(kp, self.motors_dof_idx, envs_idx=idx)

    def _reset_idx(self, mask=None):
        if mask is None:
            mask = torch.ones((self.num_envs,), dtype=torch.bool, device=gs.device)
        idx = mask.nonzero(as_tuple=False).flatten()
        if len(idx) == 0:
            return
        self.robot.set_qpos(self.init_qpos.expand(len(idx), -1), envs_idx=idx, zero_velocity=True)
        self._randomize(idx)
        self.base_pos[idx] = self.init_base_pos
        self.base_quat[idx] = self.init_base_quat
        self.projected_gravity[idx] = transform_by_quat(self.global_gravity, self.inv_base_init_quat)
        self.dof_pos[idx] = self.default_dof_pos
        for buf in (self.base_lin_vel, self.base_ang_vel, self.dof_vel, self.actions, self.last_actions,
                    self.feet_air_time, self.ext_force, self.pushed_recently):
            buf[idx] = 0.0
        self.last_contacts[idx] = False
        self.episode_length_buf[idx] = 0
        self.push_timer[idx] = rand_uniform(0.5, 1.5, (len(idx),)) * self.cfg["push_interval_s"]
        self.ext_force_timer[idx] = rand_uniform(0.5, 2.0, (len(idx),))

        self.extras["episode"] = {}
        for k, v in self.episode_sums.items():
            self.extras["episode"]["rew_" + k] = v[idx].mean() / self.cfg["episode_length_s"]
            v[idx] = 0.0
        self._resample_commands(mask)

    def _update_observation(self):
        s = self.obs_scales
        nz = self.cfg["obs_noise"] if self.randomize else None

        def noisy(x, key):
            return x + (torch.randn_like(x) * nz[key] if nz else 0.0)

        self.obs_buf = torch.cat(
            (
                noisy(self.base_lin_vel, "lin_vel") * s["lin_vel"],
                noisy(self.base_ang_vel, "ang_vel") * s["ang_vel"],
                noisy(self.projected_gravity, "gravity"),
                self.commands * self.commands_scale,
                noisy(self.dof_pos - self.default_dof_pos, "dof_pos") * s["dof_pos"],
                noisy(self.dof_vel, "dof_vel") * s["dof_vel"],
                self.actions,
            ),
            dim=-1,
        )
        priv = torch.cat(
            (
                (self.friction - 0.8) * 2.0,
                self.added_mass / 3.0,
                (self.motor_strength - 1.0) * 5.0,
                self.contacts.float(),
                self.pushed_recently,
            ),
            dim=-1,
        )
        self.priv_buf = priv

    def get_observations(self):
        return TensorDict({"policy": self.obs_buf, "privileged": self.priv_buf}, batch_size=[self.num_envs])

    def reset(self):
        self._reset_idx()
        self._refresh_state()
        self._update_observation()
        return self.get_observations()

    # =========================================================================================
    # rewards
    def _reward_tracking_lin_vel(self):
        err = torch.sum(torch.square(self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
        return torch.exp(-err / self.reward_cfg["tracking_sigma"])

    def _reward_tracking_ang_vel(self):
        err = torch.square(self.commands[:, 2] - self.base_ang_vel[:, 2])
        return torch.exp(-err / self.reward_cfg["tracking_sigma"])

    def _reward_lin_vel_z(self):
        return torch.square(self.base_lin_vel[:, 2])

    def _reward_ang_vel_xy(self):
        return torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1)

    def _reward_orientation(self):
        return torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)

    def _reward_base_height(self):
        return torch.square(self.base_pos[:, 2] - self.reward_cfg["base_height_target"])

    def _reward_action_rate(self):
        return torch.sum(torch.square(self.last_actions - self.actions), dim=1)

    def _reward_similar_to_default(self):
        return torch.sum(torch.abs(self.dof_pos - self.default_dof_pos), dim=1)

    def _reward_feet_air_time(self):
        contact = self.contacts | self.last_contacts  # filter flickering contacts
        first_contact = (self.feet_air_time > 0.0) & contact
        self.feet_air_time += self.dt
        rew = torch.sum((self.feet_air_time - self.reward_cfg["feet_air_time_target"]) * first_contact, dim=1)
        rew *= torch.norm(self.commands[:, :2], dim=1) + torch.abs(self.commands[:, 2]) > 0.1
        self.feet_air_time *= ~contact
        self.last_contacts = self.contacts.clone()
        return rew

    def _reward_feet_slip(self):
        return torch.sum(torch.norm(self.feet_vel[:, :, :2], dim=2) * self.contacts, dim=1)

    def _reward_collision(self):
        f = torch.norm(self.link_contact_force[:, self.penalized_link_idx, :], dim=2)
        return torch.sum(f > 1.0, dim=1).float()

    def _reward_stand_still(self):
        still = (torch.norm(self.commands[:, :2], dim=1) + torch.abs(self.commands[:, 2])) < 0.1
        return torch.sum(torch.abs(self.dof_pos - self.default_dof_pos), dim=1) * still

    def _reward_termination(self):
        return torch.zeros_like(self.rew_buf)  # applied in step() once termination is known
