"""Deterministic demos of the prop tasks: onto the plate, stacking, setting the table.

Tasks: apple_to_plate, block_to_plate, block_on_big_block, set_the_table
(apple then block onto the plate, one after the other), and the same four
with _real: the real 3D models (workspace_scene.PROPS real_*), the team's SAM 3D
fruit, and any scenario file (scenarios.py). Built-in tasks use the left hand;
a scenario step uses the hand it names, so right-hand and two-hand scenarios
run too (the right hand mirrors the left's grasp across the forearm).

Same method as scripted_cup_to_tray.py: only controller targets within the
operator's clip box and reach cap, plus FingerTransition open/close. The hand
stays palm down and closes over the object. The run is recorded as a
scripted_demo episode and labeled. Simulation only; not a policy.

    .venv/bin/python scripts/scripted_prop_tasks.py --task block_on_big_block
    mjpython scripts/scripted_prop_tasks.py --task set_the_table --viewer   # macOS
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripted_cup_to_tray import SLOW, Script

SIDE = "left"          # built-in tasks, and steps that name no hand
SIDES = ("left", "right")
# Object centre minus wrist site when the palm-down left hand closes over it:
# ahead of the wrist (fingers +x), toward the thumb (-y), below the palm.
# The right hand is the mirror image: its thumb is toward +y (mirror_offset).
GRASP_OFFSET = np.array([.10, -.03, -.03])
LIFT = .08
# Per-object exceptions for the scripted hand (not used by the scene or labels):
# "offset" replaces GRASP_OFFSET; "at" moves the grasp point from the object's
# bounding-box centre, in its frame. The SAM 3D apple is smaller than the
# props GRASP_OFFSET was tuned on, so the palm closes 1 cm lower; a banana's
# box centre lies inside its curve, so the hand closes on the fruit 30 mm nearer.
SCRIPTED_GRASP = {"sam_apple": {"offset": (.10, -.03, -.02)},
                  "banana": {"at": (-.030, 0)}}
# The same tweaks for scenario props using those meshes (by asset id), unless
# the scenario file gives its own (scripted.grasp). Offsets are written for the
# left hand and mirrored for the right; "at" is in the object's frame and is not.
ASSET_GRASP = {"apple": SCRIPTED_GRASP["sam_apple"], "banana": SCRIPTED_GRASP["banana"]}
# Tasks whose scripted demo uses grasp assist by default (flagged in the
# episode). This palm-down fist cannot hold the team's fruit reliably on its
# own: the 40 mm banana is too low (the fingers reach the table before they
# curl under it) and the 61 mm apple slips out in most nearby poses. With the
# assist both succeed across every pose tried.
ASSISTED_TASKS = ("sam_apple_to_plate", "banana_to_plate")
RELEASE_HEIGHT = .006
SCRIPTED_TASKS = ("apple_to_plate", "block_to_plate", "block_on_big_block", "set_the_table",
                  "apple_to_plate_real", "block_to_plate_real", "block_on_big_block_real",
                  "set_the_table_real", "sam_apple_to_plate", "banana_to_plate")
# Where each object goes on its target, relative to the target's centre. The
# plate is too small for the apple and block side by side at the centre:
# apple on the near half, block on the far half (tolerates about +/-1 cm).
PLACE_OFFSETS = {"set_the_table": {"apple": (0, -.03), "block": (0, .035)},
                 "set_the_table_real": {"real_apple": (0, -.03), "real_block": (0, .035)}}


def scripted_tasks():
    """Built-in SCRIPTED_TASKS plus every scenario (any mix of left- and right-hand steps)."""
    from workspace_scene import TASKS, task_steps
    scenario_tasks = [name for name, spec in TASKS.items()
                      if "scenario" in spec and "part_of" not in spec
                      and all(step_side(step) in SIDES for step in task_steps(name))]
    return (*SCRIPTED_TASKS, *scenario_tasks)


def step_side(step):
    """The hand a single-step task uses: the scenario's "hand", else the left."""
    from workspace_scene import TASKS
    return TASKS.get(step, {}).get("hand", SIDE)


def mirror_offset(offset, side):
    """A left-hand grasp offset (object minus wrist) for `side`: flip y for the right."""
    offset = np.array(offset, dtype=float)
    if side == "right":
        offset[1] = -offset[1]
    return offset


def uses_assist(task):
    """Default grasp assist: the fruit tasks, and scenarios unless they opt out."""
    from workspace_scene import TASKS
    spec = TASKS.get(task, {})
    return task in ASSISTED_TASKS or ("scenario" in spec and spec.get("grasp_assist", True))


def grasp_tweaks(obj):
    """Per-object grasp exceptions: built-in, then scenario file, then by mesh."""
    from workspace_scene import PROPS
    spec = PROPS.get(obj, {})
    return SCRIPTED_GRASP.get(obj) or spec.get("scripted_grasp") or ASSET_GRASP.get(spec.get("asset"), {})


def target_top(data, target):
    """Height of the surface an object is set down on."""
    from workspace_scene import TABLE_TOP, TRAY_FLOOR, object_half_height
    if target == "tray":   # the tray body sits on the table: its floor, not its rim
        return TABLE_TOP + TRAY_FLOOR
    from workspace_scene import drawer_interior, is_articulated
    if is_articulated(target):   # a drawer: its bottom, wherever the drawer is
        return data.body(target).xpos[2] + drawer_interior(target)[0][2]
    return data.body(target).xpos[2] + object_half_height(target)


def target_lift(target):
    """How high the held object's bottom must rise to clear `target`."""
    from workspace_scene import TRAY_RIM_TOP, object_half_height
    if target == "tray":
        return TRAY_RIM_TOP + .02   # rim height plus margin
    from workspace_scene import TABLE_TOP, drawer_front_top, is_articulated
    if is_articulated(target):   # over the drawer's front panel (its tallest part)
        return drawer_front_top(target) - TABLE_TOP + .02
    return 2 * object_half_height(target) + .02


def use_side(script, side):
    """Point the Script at `side`'s arm, palm down from its home orientation."""
    if script.side != side:
        script.side = side
        script.rotation = script.controller.home_rotations[side].copy()


def place_object(script, obj, target, offset=(0, 0), side=SIDE, grasp_offset=None):
    """Pick `obj` up palm down with `side`'s hand and set it on `target` (plate, block, tray or drawer).

    grasp_offset (object minus wrist, left hand) replaces the object's usual one.
    """
    from workspace_scene import object_half_height, object_start
    use_side(script, side)
    data, sites = script.data, script.controller.sites
    # Lift high enough that the object's bottom clears the target's top.
    lift = max(LIFT, target_lift(target))
    from workspace_scene import PROPS
    special = grasp_tweaks(obj)
    # "at" is in the object's own frame: turn it with a scenario prop's yaw.
    yaw = np.deg2rad(PROPS.get(obj, {}).get("yaw", 0.))
    turn = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    at = np.r_[turn @ np.asarray(special.get("at", (0, 0)), dtype=float), 0]
    grasp_offset = mirror_offset(grasp_offset if grasp_offset is not None
                                 else special.get("offset", GRASP_OFFSET), side)
    grasp = np.r_[data.body(obj).xpos[:2], object_start(obj)[2]] + at - grasp_offset
    script.move(grasp + [0, 0, LIFT])                        # above the object
    script.move(grasp, speed=SLOW)                           # lower the palm onto it
    script.hand(closed=True)
    script.move(grasp + [0, 0, lift], speed=SLOW)            # lift
    # Aim from where the object actually sits in the hand, as an operator would.
    held = data.body(obj).xpos - data.site_xpos[sites[side]]
    top = target_top(data, target)
    place = np.r_[data.body(target).xpos[:2] + offset, top + object_half_height(obj)] - held
    # Over the target, high enough that the object's bottom clears it (a
    # drawer's front panel); LIFT for the plate, tray and blocks.
    from workspace_scene import TABLE_TOP
    over = max(LIFT, TABLE_TOP + lift - top)
    script.move(place + [0, 0, over])                        # over the target
    # Let go 6 mm above the target, the middle of the range every task passed
    # with +/-3 mm placement error: 4-8 mm. set_the_table bounds it (from 9 mm
    # the dropped block knocks the apple or itself off the small plate); the
    # single tasks work across 3-16 mm.
    script.move(place + [0, 0, RELEASE_HEIGHT], speed=SLOW, settle=.6)
    script.hand(closed=False)
    script.move(place + [0, 0, .10], speed=SLOW)             # retreat straight up


def perform(script, task):
    from workspace_scene import TASKS, task_steps
    offsets = PLACE_OFFSETS.get(task) or TASKS.get(task, {}).get("place_offsets", {})
    script.hold(.5)
    for step in task_steps(task):
        obj, target = TASKS[step]["object"], TASKS[step]["target"]
        place_object(script, obj, target, offsets.get(obj, (0, 0)), step_side(step))
    script.hold(.8)                                          # let the labeler see it settle


def run(task="apple_to_plate", record_dir=None, video=False, viewer=False, auto_label=True,
        grasp_assist=None, seed=None):
    """Run once; return (episode directory, labels dict, Script).

    With `seed`, a scenario with a "randomize" block starts from that seed's
    layout, masses and frictions (randomize.py), saved in the episode.
    """
    if seed is None:
        return _run(task, record_dir, video, viewer, auto_label, grasp_assist, None)
    import randomize
    sample = randomize.sample(task, seed)
    with randomize.applied(sample):
        return _run(task, record_dir, video, viewer, auto_label, grasp_assist, sample)


def _run(task, record_dir, video, viewer, auto_label, grasp_assist, sample):
    from episode_recorder import DEFAULT_RECORD_DIR, EpisodeRecorder
    from view_dual_arms import setup
    from workspace_scene import task_props, task_steps
    if task not in scripted_tasks():
        raise ValueError(f"task must be one of {scripted_tasks()}")
    props = task_props(task)
    model, data, controller, hands = setup("human", workspace=True, props=props)
    if sample is not None:
        from randomize import apply_physics
        apply_physics(model, sample)
    assist = None
    if grasp_assist is None:
        grasp_assist = uses_assist(task)
    if grasp_assist:
        from grasp_assist import GraspAssist
        from workspace_scene import task_held_objects
        assist = GraspAssist(model, hands, task_held_objects(task))
    recorder = EpisodeRecorder(model, controller, hands, record_dir=record_dir or DEFAULT_RECORD_DIR,
                               task=task, source="scripted_demo", wrist_mode="human",
                               workspace=True, props=props, scale=.6, video=video,
                               max_seconds=120, auto_label=auto_label, assist=assist,
                               randomization=sample)
    handle = directory = None
    try:
        if viewer:
            import mujoco.viewer
            from view_dual_arms import configure_camera
            handle = mujoco.viewer.launch_passive(model, data)
            configure_camera(handle.cam, workspace=True)
        script = Script(model, data, controller, hands, recorder, handle,
                        side=step_side(task_steps(task)[0]))
        script.assist = assist
        recorder.start(data)
        perform(script, task)
        directory = recorder.stop(data, "user_stop")
    finally:
        if recorder.recording:
            recorder.stop(data, "error")
        recorder.close()
        if handle is not None:
            handle.close()
    labels = None
    if directory is not None and auto_label:
        import h5py
        from replay_data import read_episode_labels
        with h5py.File(Path(directory) / "episode.h5") as file:
            labels = read_episode_labels(file)
    return directory, labels, script


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=scripted_tasks(), default="apple_to_plate")
    parser.add_argument("--record-dir", help="Episode folder (default: data/episodes in the project)")
    parser.add_argument("--video", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--viewer", action="store_true", help="Watch in the MuJoCo viewer (mjpython on macOS)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Randomize the layout, masses and frictions from this seed "
                             '(scenarios with a "randomize" block; saved in the episode)')
    parser.add_argument("--episodes", type=int, default=1,
                        help="With --seed: record this many episodes, seeds SEED, SEED+1, ...")
    parser.add_argument("--grasp-assist", action=argparse.BooleanOptionalAction, default=None,
                        help="Weld the closed hand to the object, flagged in the episode "
                             f"(default: on for {', '.join(ASSISTED_TASKS)} and scenarios)")
    args = parser.parse_args(argv)
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    if args.episodes > 1 and args.seed is None:
        parser.error("--episodes needs --seed")
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be >= 0")
    if args.seed is not None:
        import randomize
        if not randomize.spec(args.task):
            parser.error(f'--seed: {args.task} has no "randomize" block in its scenario file')
    if args.episodes > 1:
        return run_batch(args)
    directory, labels, script = run(args.task, args.record_dir, video=args.video, viewer=args.viewer,
                                    grasp_assist=args.grasp_assist, seed=args.seed)
    return report(labels, script)


def run_batch(args):
    """Record one episode per seed and print one line each, then the success count."""
    import contextlib
    import io
    successes = 0
    for seed in range(args.seed, args.seed + args.episodes):
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                directory, labels, _ = run(args.task, args.record_dir, video=args.video,
                                           grasp_assist=args.grasp_assist, seed=seed)
        except ValueError as exc:   # no valid layout for this seed
            print(f"seed {seed}: skipped ({exc})")
            continue
        outcome = (labels or {}).get("outcome") or {}
        ok = bool(outcome.get("success"))
        successes += ok
        result = "SUCCESS" if ok else f"FAIL ({outcome.get('failure_reason')})"
        print(f"seed {seed}: {result}  {Path(directory).name if directory else ''}")
    print(f"{successes}/{args.episodes} succeeded")
    return 0 if successes == args.episodes else 1


def report(labels, script):
    if labels is None:
        print("No labels (labeling failed or nothing recorded).")
        return 1
    outcome = labels["outcome"]
    phases = []
    for segment in labels["segments"]:
        if not phases or phases[-1] != segment["phase"]:
            phases.append(segment["phase"])
    result = "SUCCESS" if outcome["success"] else f"FAIL ({outcome['failure_reason']})"
    print(f"Outcome: {result}, confidence {outcome['confidence']:.2f}; phases: {' > '.join(phases)}")
    print(f"Largest requested-target clipping: {script.max_reach_error * 1000:.1f} mm")
    return 0 if outcome["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
