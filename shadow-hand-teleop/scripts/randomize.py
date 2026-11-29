"""Seeded random layouts and physics for scenario tasks (HOL-51).

A scenario file opts in with a "randomize" block (see scenarios.py). Given a
seed, sample() draws each listed object's start spot and yaw within its
range, and keeps drawing until the layout is valid:

* every object fully on the worktop,
* no footprints overlapping (with each other, the cup and the tray),
* each step's hand reaches the object and its target (the same simulated
  reach test as scenario_tool.py check).

It then draws a mass and sliding-friction scale per listed object. The same
seed always gives the same sample. A sample is a plain dict, saved in the
episode's metadata ("randomization"), so an episode can be rebuilt:

    sample = randomize.sample("fruit_to_plate", seed=7)
    with randomize.applied(sample):          # object spots for this layout
        model, data, controller, hands = setup("human", workspace=True, props=...)
        randomize.apply_physics(model, sample)

applied() changes workspace_scene.PROPS in place (the model build, the
recorder's start check and the scripted demo all read object spots from
there) and puts it back afterwards. Simulation only: the randomized masses
and frictions are not measured values.
"""
from __future__ import annotations

import contextlib
import io
from contextlib import contextmanager

import numpy as np

SCHEMA = "lab3l.randomization"
VERSION = 1
MAX_ATTEMPTS = 200
_PROBE = None   # (model, data, controller): arms, cup and tray, no props, built once


def spec(task):
    """The task's randomize block, or None if it has none."""
    from workspace_scene import TASKS
    return TASKS.get(task, {}).get("randomize")


def _probe():
    """A scene for reach tests. Props are left out so they never block the arm."""
    global _PROBE
    if _PROBE is None:
        from view_dual_arms import setup
        with contextlib.redirect_stdout(io.StringIO()):
            model, data, controller, _ = setup("human", workspace=True, props=())
        _PROBE = (model, data, controller)
    return _PROBE


def _layout_problem(task, check_reach=True):
    """Why the current PROPS layout is unusable for `task`, or None if it is fine."""
    import scenario_tool
    import scenarios
    from workspace_scene import TASKS, task_props, task_steps
    names = task_props(task)
    for name in names:
        if scenarios.off_worktop(name):
            return f"{name} off the worktop"
    clashes = scenarios.overlaps(names)
    if clashes:
        return "overlap: " + ", ".join(f"{a}/{b}" for a, b in clashes)
    if check_reach:
        for step in task_steps(task):
            side = TASKS[step].get("hand", "left")
            for label, goal in scenario_tool.step_goals(TASKS[step]["object"], TASKS[step]["target"], side):
                if scenario_tool.reach_error(_probe(), side, goal) > scenario_tool.REACH_TOLERANCE:
                    return f"{TASKS[step]['object']} {label} out of reach"
    return None


def place(sample):
    """Put each sampled object at its sampled spot and yaw in PROPS; return what to restore."""
    from workspace_scene import PROPS
    saved = {name: (PROPS[name]["xy"], PROPS[name].get("yaw")) for name in sample["objects"]}
    for name, values in sample["objects"].items():
        PROPS[name]["xy"] = tuple(values["xy"])
        PROPS[name]["yaw"] = values["yaw_degrees"]
    return saved


def restore(saved):
    """Undo place()."""
    from workspace_scene import PROPS
    for name, (xy, yaw) in saved.items():
        PROPS[name]["xy"] = xy
        if yaw is None:
            PROPS[name].pop("yaw", None)
        else:
            PROPS[name]["yaw"] = yaw


@contextmanager
def applied(sample):
    """place() for the duration of a with block."""
    saved = place(sample)
    try:
        yield sample
    finally:
        restore(saved)


def sample(task, seed, max_attempts=MAX_ATTEMPTS, check_reach=True):
    """Draw a valid layout and physics for `task` from `seed`; raise ValueError if none is found."""
    from workspace_scene import PROPS
    ranges = spec(task)
    if not ranges:
        raise ValueError(f'task "{task}" has no "randomize" block in its scenario file')
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a whole number >= 0")
    rng = np.random.default_rng(int(seed))
    base = {name: (np.asarray(PROPS[name]["xy"], dtype=float), float(PROPS[name].get("yaw", 0.)))
            for name in ranges["objects"]}
    last = None
    for attempt in range(1, max_attempts + 1):
        objects = {}
        for name, limits in ranges["objects"].items():
            xy, yaw = base[name]
            shift = rng.uniform(-limits["position_m"], limits["position_m"], size=2)
            turn = rng.uniform(-limits["yaw_degrees"], limits["yaw_degrees"])
            objects[name] = {"xy": [round(float(v), 4) for v in xy + shift],
                             "yaw_degrees": round(float((yaw + turn + 180) % 360 - 180), 2)}
        draft = {"objects": objects}
        with applied(draft):
            last = _layout_problem(task, check_reach)
        if last is None:
            break
    else:
        raise ValueError(f'no valid layout for "{task}" in {max_attempts} tries with seed {seed} '
                         f"(last: {last}); make the randomize ranges smaller")
    for name, values in objects.items():
        for key in ("mass_scale", "friction_scale"):
            low, high = ranges.get(key, (1., 1.))
            values[key] = round(float(rng.uniform(low, high)), 4)
    return {"schema": SCHEMA, "version": VERSION, "task": task, "seed": int(seed),
            "attempts": attempt, "reach_checked": bool(check_reach), "objects": objects}


def apply_physics(model, sample):
    """Scale each sampled object's mass (and inertia, same shape) and sliding friction in `model`."""
    import mujoco
    for name, values in sample["objects"].items():
        body = model.body(name).id
        mass = values.get("mass_scale", 1.)
        model.body_mass[body] *= mass
        model.body_inertia[body] *= mass
        geoms = np.flatnonzero(model.geom_bodyid == body)
        model.geom_friction[geoms, 0] *= values.get("friction_scale", 1.)
    mujoco.mj_setConst(model, mujoco.MjData(model))
