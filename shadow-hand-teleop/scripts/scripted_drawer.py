"""Deterministic demos of the HOL-50 drawer tasks: open_drawer, close_drawer,
block_to_drawer and block_in_drawer.

Same method as scripted_cup_to_tray.py and scripted_prop_tasks.py: only
controller targets within the operator's clip box and reach cap (Script), and
finger commands. The left hand (the drawer sits in front of it) stays palm
down.

- open: hover in front of and above the handle with the fingers curled into a
  hook, lower them behind the bar, pull the wrist back 12 cm (the hook holds:
  the drawer needs well under 1 N), lift the fingers out, back away, open.
- close: make a fist, press the knuckles on the handle bar, push the wrist
  forward until the drawer is shut, back away.
- block_to_drawer (drawer starts open): pick the block up palm down
  (scripted_prop_tasks.place_object), lower it into the drawer near its front
  wall, let go 6 mm above the bottom, lift straight out.
- block_in_drawer: open, then block_to_drawer, then back to home, then close.
  The block sits behind the drawer front, so the fist pushing the front never
  touches it.

The run is recorded as a scripted_demo episode and labeled. Simulation only;
not a policy.

    .venv/bin/python scripts/scripted_drawer.py --task open_drawer
    .venv/bin/python scripts/scripted_drawer.py --task block_in_drawer
    mjpython scripts/scripted_drawer.py --task close_drawer --viewer   # macOS
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripted_cup_to_tray import SLOW, Script

TASKS = ("open_drawer", "close_drawer", "block_to_drawer", "block_in_drawer")
SIDE = "left"
# Finger shapes (FF/MF/RF/LF J3 = knuckle, J0 = the two outer joints together;
# the thumb stays open). HOOK curls the outer joints so the fingertips point
# down and can drop behind the bar. FIST curls the knuckles to their limit,
# so a push on the backs of the fingers goes straight into the palm (a half
# fist yields at the knuckles and the drawer stops part way).
HOOK = {"J3": .25, "J0": 2.4}
FIST = {"J3": 1.57, "J0": 2.9}
OPEN = {"J3": 0., "J0": 0.}
SHAPE_SECONDS = .6
# Hook approach relative to check_reach.DRAWER_HOOK (wrist minus handle):
# back toward the operator and up, then forward, then down behind the bar.
HOVER = np.array([-.04, 0, .06])
OVER = np.array([0, 0, .05])
PULL_SPEED = .05            # m/s along the pull
# Push: wrist minus the handle-bar centre for a palm-down FIST. The backs of
# the fingers form a flat face ~13.5 cm ahead of the wrist, from wrist height
# down 5 cm, so with the wrist 4.5 cm above the bar it covers bar and front.
PUSH = np.array([-.141, .01, .045])
PRESS = .006                # push this far past closed so it shuts fully


def shape(script, values, seconds=SHAPE_SECONDS):
    """Ease the side's four fingers to `values` (thumb untouched) over `seconds`."""
    hands, ctrl = script.hands[script.side], script.data.ctrl
    ids = [hands[f"{p}{j}"] for p in ("FF", "MF", "RF", "LF") for j in ("J3", "J0")]
    goal = np.array([values[j] for p in ("FF", "MF", "RF", "LF") for j in ("J3", "J0")])
    goal = np.clip(goal, script.model.actuator_ctrlrange[ids, 0], script.model.actuator_ctrlrange[ids, 1])
    start = ctrl[ids].copy()
    begin = script.data.time
    while script.data.time - begin < seconds:
        fraction = min(1., (script.data.time - begin) / seconds)
        ctrl[ids] = start + fraction * fraction * (3 - 2 * fraction) * (goal - start)
        script.step()
    ctrl[ids] = goal
    script.hold(.2)


def joint_value(script, task):
    from workspace_scene import task_articulation
    joint = script.model.joint(task_articulation(task)["joint"])
    return float(script.data.qpos[joint.qposadr[0]])


def open_drawer(script, task="open_drawer"):
    from check_reach import hook_offset
    from workspace_scene import ARTICULATED, handle_center, task_articulation
    prop = task_articulation(task)["prop"]
    travel = ARTICULATED[prop]["travel"]
    hook = handle_center(prop) + hook_offset(script.side)
    script.hold(.5)
    shape(script, HOOK)
    script.move(hook + HOVER)                                 # in front of and above the bar
    script.move(hook + OVER, speed=SLOW)                      # fingertips over the bar
    script.move(hook, speed=SLOW)                             # down behind it
    pulled = hook - [travel + PRESS, 0, 0]                     # a little past the stop
    script.move(pulled, speed=PULL_SPEED, settle=.3)          # pull 12 cm toward the operator
    # Let go without touching the drawer again: lift the hooked fingertips
    # straight up out of the gap behind the bar, back off, then open.
    script.move(pulled + OVER, speed=SLOW)
    script.move(pulled + HOVER, speed=SLOW)
    shape(script, OPEN)
    script.move(script.controller.home[script.side], settle=.8)


def close_drawer(script, task="close_drawer"):
    from check_reach import hook_offset
    from workspace_scene import handle_center, task_articulation
    art = task_articulation(task)
    mirror = [1, 1, 1] if script.side == "left" else [1, -1, 1]
    opening = joint_value(script, task)   # the task start, or wherever block_in_drawer left it
    push = handle_center(art["prop"], opening) + PUSH * mirror
    script.hold(.5)
    shape(script, FIST)
    script.move(push + [-.05, 0, .04])                        # in front of the handle
    script.move(push - [.015, 0, 0], speed=SLOW)              # knuckles just short of the bar
    script.move(push + [opening + PRESS, 0, 0], speed=PULL_SPEED, settle=.3)   # push it shut
    script.move(push + [opening - .06, 0, .04], speed=SLOW)                   # back off
    shape(script, OPEN)
    script.move(script.controller.home[script.side], settle=.8)


def block_to_drawer(script, task="block_to_drawer"):
    # The grasp offset and drop spot are measured in check_reach (DRAWER_BLOCK_*).
    from check_reach import DRAWER_BLOCK_GRASP, DRAWER_BLOCK_PLACE
    from scripted_prop_tasks import place_object
    from workspace_scene import TASKS as ALL_TASKS
    spec = ALL_TASKS[task]
    script.hold(.5)
    place_object(script, spec["object"], spec["target"], DRAWER_BLOCK_PLACE, script.side,
                 grasp_offset=DRAWER_BLOCK_GRASP)
    script.move(script.controller.home[script.side], settle=.5)


def block_in_drawer(script, task="block_in_drawer"):
    open_drawer(script, "open_drawer")
    block_to_drawer(script, "block_to_drawer")
    close_drawer(script, "close_drawer")
    script.hold(.8)                                           # let the labeler see it settle


PERFORM = {"open_drawer": open_drawer, "close_drawer": close_drawer,
           "block_to_drawer": block_to_drawer, "block_in_drawer": block_in_drawer}


def run(task="open_drawer", record_dir=None, video=False, viewer=False, auto_label=True, grasp_assist=False):
    """Run once; return (episode directory, labels dict, Script)."""
    from workspace_scene import task_layout
    if task not in TASKS:
        raise ValueError(f"task must be one of {TASKS}")
    with task_layout(task):   # block_in_drawer's block start spot, undone afterwards
        return _run(task, record_dir, video, viewer, auto_label, grasp_assist)


def _run(task, record_dir, video, viewer, auto_label, grasp_assist):
    from episode_recorder import DEFAULT_RECORD_DIR, EpisodeRecorder
    from view_dual_arms import setup
    from workspace_scene import TASKS as ALL_TASKS, task_held_objects, task_props
    props = task_props(task)
    model, data, controller, hands = setup("human", workspace=True, props=props, task=task)
    assist = None
    if grasp_assist:
        from grasp_assist import GraspAssist
        assist = GraspAssist(model, hands, task_held_objects(task))
    recorder = EpisodeRecorder(model, controller, hands, record_dir=record_dir or DEFAULT_RECORD_DIR,
                               task=task, source="scripted_demo", wrist_mode="human",
                               workspace=True, props=props, scale=.6, video=video,
                               max_seconds=120, auto_label=auto_label, assist=assist)
    handle = directory = None
    try:
        if viewer:
            import mujoco.viewer
            from view_dual_arms import configure_camera
            handle = mujoco.viewer.launch_passive(model, data)
            configure_camera(handle.cam, workspace=True)
        script = Script(model, data, controller, hands, recorder, handle,
                        side=ALL_TASKS[task].get("hand", SIDE))
        script.assist = assist
        recorder.start(data)
        PERFORM[task](script, task)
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
    from scripted_prop_tasks import report
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=TASKS, default="open_drawer")
    parser.add_argument("--record-dir", help="Episode folder (default: data/episodes in the project)")
    parser.add_argument("--video", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--viewer", action="store_true", help="Watch in the MuJoCo viewer (mjpython on macOS)")
    parser.add_argument("--grasp-assist", action=argparse.BooleanOptionalAction, default=False,
                        help="Weld the closed hand to the drawer, flagged in the episode (default: off)")
    args = parser.parse_args(argv)
    directory, labels, script = run(args.task, args.record_dir, video=args.video, viewer=args.viewer,
                                    grasp_assist=args.grasp_assist)
    return report(labels, script)


if __name__ == "__main__":
    raise SystemExit(main())
