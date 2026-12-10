"""Vision-language layer: Gemini Robotics-ER grounds objects in an overhead image and
turns a free-form (Japanese) instruction into a validated sequence of locomotion skills.

The API key is read from the GEMINI_API_KEY environment variable. Every request/response is
cached in plans/ so that the demo can be replayed offline (``--offline``) and audited.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

PLAN_DIR = Path(__file__).resolve().parent.parent / "plans"
DEFAULT_MODEL = os.environ.get("PAI_PLANNER_MODEL", "gemini-robotics-er-2-preview")
FALLBACK_MODEL = "gemini-3.5-flash"

# ---------------------------------------------------------------------------------------------
# Skill library exposed to the language model (the RL policy only understands velocities)
# ---------------------------------------------------------------------------------------------
SKILLS = {
    "go_to": "Walk to an object and stop in front of it. args: {target: <object name>, stop_distance_m: 0.4-2.0}",
    "go_to_xy": "Walk to a point on the floor (world frame, metres). args: {x: float, y: float}",
    "walk": "Walk a straight distance keeping the current heading. args: {direction: forward|backward|left|right, distance_m: 0.1-4.0}",
    "turn": "Turn in place. args: {angle_deg: -360..360 (positive = counter-clockwise / left)}",
    "face": "Turn in place to face an object. args: {target: <object name>}",
    "circle": "Walk around an object. args: {target: <object name>, radius_m: 0.6-2.0, laps: 0.25-3, direction: ccw|cw}",
    "push_box": "Push a movable box until it reaches a goal object/area. args: {box: <object name>, goal: <object name>}",
    "wait": "Stand still. args: {seconds: 0.5-10}",
}

LIMITS = {
    "stop_distance_m": (0.4, 2.0),
    "distance_m": (0.1, 4.0),
    "angle_deg": (-360.0, 360.0),
    "radius_m": (0.6, 2.0),
    "laps": (0.25, 3.0),
    "seconds": (0.5, 10.0),
    "x": (-4.5, 4.5),
    "y": (-4.5, 4.5),
}


@dataclass
class Step:
    skill: str
    args: dict = field(default_factory=dict)

    def label(self) -> str:
        a, s = self.args, self.skill
        try:
            if s == "go_to":
                return f"go_to({a['target']}, {a.get('stop_distance_m', 0.7):.1f}m手前)"
            if s == "circle":
                return f"circle({a['target']}, r={a['radius_m']:.1f}m, {a['laps']:g}周, {a['direction']})"
            if s == "push_box":
                return f"push_box({a['box']} → {a['goal']})"
            if s == "walk":
                return f"walk({a['direction']} {a['distance_m']:.1f}m)"
            if s == "turn":
                return f"turn({a['angle_deg']:+.0f}°)"
            if s == "face":
                return f"face({a['target']})"
            if s == "wait":
                return f"wait({a['seconds']:.1f}s)"
            if s == "go_to_xy":
                return f"go_to_xy({a['x']:.1f}, {a['y']:.1f})"
        except (KeyError, TypeError, ValueError):
            pass
        return f"{s}(" + ", ".join(f"{k}={v}" for k, v in a.items()) + ")"


class PlanError(ValueError):
    pass


# ---------------------------------------------------------------------------------------------
# Gemini client with on-disk cache
# ---------------------------------------------------------------------------------------------
class GeminiClient:
    def __init__(self, model: str = DEFAULT_MODEL, offline: bool = False):
        self.model = model
        self.offline = offline
        self._client = None
        PLAN_DIR.mkdir(parents=True, exist_ok=True)

    def _get_client(self):
        if self._client is None:
            from google import genai  # imported lazily so that offline replay needs no SDK/API key
            from google.genai import types

            key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if not key:
                raise RuntimeError("Set GEMINI_API_KEY (or run with --offline to replay cached plans).")
            # preview models (Gemini Robotics-ER) are served on the v1beta endpoint only
            self._client = genai.Client(api_key=key, http_options=types.HttpOptions(api_version="v1beta"))
        return self._client

    def generate(self, tag: str, prompt: str, image_png: bytes | None = None, temperature: float = 0.2) -> dict:
        h = hashlib.sha1((prompt + (hashlib.sha1(image_png).hexdigest() if image_png else "")).encode()).hexdigest()[:12]
        cache = PLAN_DIR / f"{tag}_{h}.json"
        if cache.exists():
            return json.loads(cache.read_text(encoding="utf-8"))
        if self.offline:
            # the simulator is not bit-exact across runs, so the robot pose in the prompt may differ slightly:
            # fall back to the newest cached answer for the same instruction (planning) / the same tag (perception)
            key = re.search(r'User instruction \(may be Japanese\): "(.*?)"', prompt)
            cands = [
                c for c in PLAN_DIR.glob(f"{tag}_*.json")
                if key is None or key.group(0) in json.loads(c.read_text(encoding="utf-8"))["prompt"]
            ]
            if not cands:
                raise RuntimeError(f"No cached response for {cache.name} in offline mode")
            return json.loads(max(cands, key=lambda c: c.stat().st_mtime).read_text(encoding="utf-8"))

        from google.genai import types

        parts = []
        if image_png is not None:
            parts.append(types.Part.from_bytes(data=image_png, mime_type="image/png"))
        parts.append(prompt)
        cfg = types.GenerateContentConfig(temperature=temperature, response_mime_type="application/json")
        t0 = time.time()
        last_err = None
        for model in (self.model, FALLBACK_MODEL):
            try:
                resp = self._get_client().models.generate_content(model=model, contents=parts, config=cfg)
                text = resp.text
                break
            except Exception as e:  # network / quota errors -> fall back to a second model
                print(f"[planner] {model} failed: {str(e)[:160]}")
                last_err = e
        else:
            raise RuntimeError(f"Gemini request failed: {last_err}")
        record = {"tag": tag, "model": model, "latency_s": round(time.time() - t0, 2), "prompt": prompt, "response": text}
        cache.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        return record


def _parse_json(text: str):
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    return json.loads(text)


# ---------------------------------------------------------------------------------------------
# 1) Perception: point at objects in the overhead image (Gemini Robotics-ER pointing format)
# ---------------------------------------------------------------------------------------------
PERCEPTION_PROMPT = """You are the perception module of a quadruped robot. The image is a top-down view of the arena.
Point to every distinct object on the floor (boxes, pillars, flat coloured goal pads) and to the robot dog itself.
Answer as a JSON list: [{{"point": [y, x], "label": "<short English name with colour, e.g. red box>", "kind": "box|pillar|goal|robot"}}].
Points are [y, x] normalised to 0-1000. Use the object's centre. Expected objects (hint): {hint}"""


def perceive(client: GeminiClient, image_png: bytes, pixel_to_world, hint: str) -> tuple[dict, dict]:
    """Returns ({label: {"xy": (x, y), "kind": str}}, raw_record)."""
    rec = client.generate("perception", PERCEPTION_PROMPT.format(hint=hint), image_png=image_png, temperature=0.0)
    items = _parse_json(rec["response"])
    objects = {}
    for it in items:
        y, x = it["point"]
        label = it["label"].strip().lower()
        objects[label] = {"xy": pixel_to_world(x / 1000.0, y / 1000.0), "kind": it.get("kind", "object")}
    return objects, rec


# ---------------------------------------------------------------------------------------------
# 2) Planning: instruction -> skill sequence, with schema validation and a self-correction loop
# ---------------------------------------------------------------------------------------------
PLANNER_PROMPT = """You are the task planner of a Unitree Go2 quadruped robot in a physics simulator.
A learned reinforcement-learning walking policy executes velocity commands; you must compose the following skills:
{skills}

World frame: x = forward from the robot's start, y = left, metres. Robot pose now: x={rx:.2f}, y={ry:.2f}, heading={ryaw:.0f} deg.
Objects detected by the vision module (name: position, kind):
{objects}

Rules:
- Use only the skills above and only object names from the list (exact spelling).
- Keep numeric arguments inside the given ranges. Pillars are obstacles: plan around them, do not walk through them.
- If the instruction is impossible or unsafe, return an empty plan and explain why.

User instruction (may be Japanese): "{instruction}"

Answer JSON: {{"reasoning_ja": "<1-2 short Japanese sentences>", "plan": [{{"skill": "...", "args": {{...}}}}]}}{feedback}"""


def _clamp_arg(name, v):
    lo, hi = LIMITS[name]
    return float(min(max(float(v), lo), hi))


def validate_plan(raw_plan, objects) -> list[Step]:
    if not isinstance(raw_plan, list):
        raise PlanError("plan must be a list")
    names = set(objects)
    steps = []
    for i, s in enumerate(raw_plan):
        skill = s.get("skill")
        args = dict(s.get("args") or {})
        if skill not in SKILLS:
            raise PlanError(f"step {i}: unknown skill '{skill}'")
        for key in ("target", "box", "goal"):
            if key in args:
                lbl = str(args[key]).strip().lower()
                if lbl not in names:
                    raise PlanError(f"step {i}: unknown object '{args[key]}' (known: {sorted(names)})")
                args[key] = lbl
        for key in list(args):
            if key in LIMITS:
                args[key] = _clamp_arg(key, args[key])
        if skill == "walk" and args.get("direction") not in ("forward", "backward", "left", "right"):
            raise PlanError(f"step {i}: walk.direction must be forward|backward|left|right")
        if skill == "circle":
            args.setdefault("direction", "ccw")
            args.setdefault("radius_m", 1.0)
            args.setdefault("laps", 1.0)
        if skill == "push_box" and objects[args["box"]]["kind"] != "box":
            raise PlanError(f"step {i}: '{args['box']}' is not a movable box")
        steps.append(Step(skill, args))
    return steps


def plan(client: GeminiClient, instruction: str, objects: dict, robot_pose, max_retries: int = 2):
    rx, ry, ryaw = robot_pose
    obj_txt = "\n".join(f"- {k}: ({v['xy'][0]:.2f}, {v['xy'][1]:.2f}), {v['kind']}" for k, v in objects.items() if v["kind"] != "robot")
    skills_txt = "\n".join(f"- {k}: {v}" for k, v in SKILLS.items())
    feedback = ""
    records = []
    for _ in range(max_retries + 1):
        prompt = PLANNER_PROMPT.format(
            skills=skills_txt, objects=obj_txt, rx=rx, ry=ry, ryaw=math.degrees(ryaw), instruction=instruction, feedback=feedback
        )
        rec = client.generate("plan", prompt)
        records.append(rec)
        try:
            data = _parse_json(rec["response"])
            steps = validate_plan(data.get("plan", []), {k: v for k, v in objects.items() if v["kind"] != "robot"})
            return steps, data.get("reasoning_ja", ""), records
        except (PlanError, json.JSONDecodeError, AttributeError) as e:
            feedback = f"\n\nYour previous answer was rejected by the validator: {e}. Fix it."
    raise PlanError(f"planner failed after retries: {feedback}")
