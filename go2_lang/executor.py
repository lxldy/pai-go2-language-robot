"""Skill executor: turns each planned skill into a stream of (vx, vy, yaw_rate) commands for the
RL policy using simple closed-loop geometric controllers (50 Hz)."""

from __future__ import annotations

import math

import numpy as np

VX_MAX, VX_MIN, VY_MAX, WZ_MAX = 0.8, -0.5, 0.4, 1.0
V_MIN = 0.2  # policy dead-band: commands below 0.15 m/s were trained as "stand still"


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def world_to_body(vec, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c * vec[0] + s * vec[1], -s * vec[0] + c * vec[1]])


def clip_cmd(vx, vy, wz):
    return (float(np.clip(vx, VX_MIN, VX_MAX)), float(np.clip(vy, -VY_MAX, VY_MAX)), float(np.clip(wz, -WZ_MAX, WZ_MAX)))


class SkillRunner:
    """Stateful controller for one skill. `update(world)` returns (cmd, done)."""

    def __init__(self, step, world):
        self.step = step
        self.skill = step.skill
        self.args = step.args
        self.t = 0.0
        self.state = {}
        p, yaw = world.robot_xy(), world.robot_yaw()
        self.start_xy, self.start_yaw = p.copy(), yaw
        a = self.args
        if self.skill == "walk":
            d = a["distance_m"]
            local = {"forward": (d, 0), "backward": (-d, 0), "left": (0, d), "right": (0, -d)}[a["direction"]]
            c, s = math.cos(yaw), math.sin(yaw)
            self.state["goal"] = p + np.array([c * local[0] - s * local[1], s * local[0] + c * local[1]])
        elif self.skill == "turn":
            self.state["yaw_goal"] = yaw + math.radians(a["angle_deg"])
        elif self.skill == "circle":
            c = world.obj_xy(a["target"])
            self.state["phi_prev"] = math.atan2(p[1] - c[1], p[0] - c[0])
            self.state["phi_acc"] = 0.0
        elif self.skill == "push_box":
            self.state["phase"] = "approach"
        self.timeout = {"wait": a.get("seconds", 1.0) + 0.01}.get(self.skill, 60.0)

    # ---- helpers -------------------------------------------------------------------------------
    @staticmethod
    def _goto(p, yaw, goal, v_max=VX_MAX, tol=0.15, face=None):
        """Holonomic point-to-point controller: walk forward towards goal, small lateral correction."""
        e = goal - p
        d = float(np.linalg.norm(e))
        heading = math.atan2(e[1], e[0]) if face is None else face
        he = wrap(heading - yaw)
        eb = world_to_body(e, yaw)
        vx = min(v_max, 1.2 * d) * max(0.0, math.cos(he)) ** 2 if face is None else 1.2 * eb[0]
        vy = 0.8 * eb[1] if (d < 0.6 or face is not None) else 0.0
        wz = 2.0 * he
        # The policy was trained to treat |v_xy| < 0.15 m/s as "stand still", so a plain P-controller stalls
        # just before the goal. Keep at least V_MIN while outside the tolerance (and roughly facing the goal).
        speed = math.hypot(vx, vy)
        if d >= tol and 1e-6 < speed < V_MIN and (face is not None or abs(he) < math.radians(35)):
            vx, vy = vx * V_MIN / speed, vy * V_MIN / speed
        return clip_cmd(vx, vy, wz), d < tol

    # ---- main update ----------------------------------------------------------------------------
    def update(self, world, dt):
        self.t += dt
        p, yaw = world.robot_xy(), world.robot_yaw()
        a, sk = self.args, self.skill
        if self.t > self.timeout:
            return (0.0, 0.0, 0.0), True

        if sk == "wait":
            return (0.0, 0.0, 0.0), False

        if sk == "go_to_xy":
            return self._goto(p, yaw, np.array([a["x"], a["y"]]))

        if sk == "go_to":
            target = world.obj_xy(a["target"])
            stop = a.get("stop_distance_m", 0.7) + world.obj_radius(a["target"])
            e = target - p
            d = float(np.linalg.norm(e))
            goal = target - e / max(d, 1e-6) * stop
            cmd, _ = self._goto(p, yaw, goal)
            facing = abs(wrap(math.atan2(e[1], e[0]) - yaw)) < math.radians(8)
            if d - stop < 0.12:
                cmd = clip_cmd(0.0, 0.0, 2.0 * wrap(math.atan2(e[1], e[0]) - yaw))
                return cmd, facing
            return cmd, False

        if sk == "walk":
            goal = self.state["goal"]
            cmd, done = self._goto(p, yaw, goal, tol=0.08, face=self.start_yaw)
            return cmd, done

        if sk == "turn":
            err = wrap(self.state["yaw_goal"] - yaw) if abs(a["angle_deg"]) < 180 else self._turn_err_acc(yaw)
            return clip_cmd(0.0, 0.0, 2.5 * err), abs(err) < math.radians(3)

        if sk == "face":
            e = world.obj_xy(a["target"]) - p
            err = wrap(math.atan2(e[1], e[0]) - yaw)
            return clip_cmd(0.0, 0.0, 2.5 * err), abs(err) < math.radians(4)

        if sk == "circle":
            return self._circle(world, p, yaw)

        if sk == "push_box":
            return self._push(world, p, yaw)

        raise ValueError(sk)

    def _turn_err_acc(self, yaw):
        # large turns: integrate yaw so that e.g. 360 deg is not "already done"
        prev = self.state.get("yaw_prev", self.start_yaw)
        self.state["yaw_acc"] = self.state.get("yaw_acc", 0.0) + wrap(yaw - prev)
        self.state["yaw_prev"] = yaw
        return math.radians(self.args["angle_deg"]) - self.state["yaw_acc"]

    def _circle(self, world, p, yaw):
        a = self.args
        c = world.obj_xy(a["target"])
        r = a["radius_m"] + world.obj_radius(a["target"])
        sgn = 1.0 if a["direction"] == "ccw" else -1.0
        rel = p - c
        dist = float(np.linalg.norm(rel))
        phi = math.atan2(rel[1], rel[0])
        self.state["phi_acc"] += wrap(phi - self.state["phi_prev"])
        self.state["phi_prev"] = phi
        if dist > r + 0.5 and abs(self.state["phi_acc"]) < 0.05:
            # still far away: first walk to the closest point of the circle
            cmd, _ = self._goto(p, yaw, c + rel / dist * r, tol=0.3)
            return cmd, False
        r_hat = rel / max(dist, 1e-6)
        t_hat = sgn * np.array([-r_hat[1], r_hat[0]])
        v = 0.55
        desired = v * t_hat - 1.5 * (dist - r) * r_hat
        heading = math.atan2(desired[1], desired[0])
        he = wrap(heading - yaw)
        wz = sgn * v / r + 2.0 * he
        cmd = clip_cmd(v * max(0.0, math.cos(he)), 0.0, wz)
        done = sgn * self.state["phi_acc"] >= 2 * math.pi * a["laps"]
        return cmd, done

    def _push(self, world, p, yaw):
        a = self.args
        b = world.obj_xy(a["box"])
        g = world.obj_xy(a["goal"])
        half = world.obj_radius(a["box"])
        to_goal = g - b
        dg = float(np.linalg.norm(to_goal))
        if dg < 0.25:
            return (0.0, 0.0, 0.0), True
        u = to_goal / dg
        n = np.array([-u[1], u[0]])
        approach = b - u * (half + 0.55)
        st = self.state
        rel = p - b
        along, lateral = float(rel @ u), float(rel @ n)

        if st["phase"] == "approach":
            if along > -half - 0.2:  # robot is beside/in front of the box -> detour around it
                side = 1.0 if lateral >= 0 else -1.0
                way = b + n * side * (half + 0.75) - u * (half + 0.3)
                cmd, near = self._goto(p, yaw, way, tol=0.25)
                return cmd, False
            cmd, near = self._goto(p, yaw, approach, tol=0.12)
            if near:
                st["phase"] = "align"
            return cmd, False

        if st["phase"] == "align":
            err = wrap(math.atan2(u[1], u[0]) - yaw)
            eb = world_to_body(approach - p, yaw)
            if abs(err) < math.radians(6) and abs(eb[1]) < 0.10:
                st["phase"] = "push"
            vx, vy = 0.8 * eb[0], 1.0 * eb[1]
            sp = math.hypot(vx, vy)
            if 0.10 <= abs(eb[1]) and sp < V_MIN:  # avoid the policy dead-band while correcting sideways
                vx, vy = vx * V_MIN / sp, vy * V_MIN / sp
            return clip_cmd(vx, vy, 2.5 * err), False

        # push phase: keep the box centred in front of the robot and steer the box towards the goal
        if along > -half + 0.05 or abs(lateral) > 0.45 or np.linalg.norm(rel) > half + 1.0:
            st["phase"] = "approach"  # lost contact -> re-approach from behind
            return (0.0, 0.0, 0.0), False
        # heading follows the box->goal direction while the lateral velocity keeps the box centred in front of
        # the trunk: together they drive robot, box and goal onto one line (quasi-static pushing).
        goal_dir = math.atan2(u[1], u[0])
        he = wrap(goal_dir - yaw)
        eb_box = world_to_body(b - p, yaw)
        vx = (0.35 if dg > 0.6 else 0.22) * max(0.0, math.cos(he))
        vy = 1.2 * eb_box[1]
        return clip_cmd(vx, vy, 2.0 * he), False
