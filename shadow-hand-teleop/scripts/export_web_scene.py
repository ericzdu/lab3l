"""Export task scenes for the browser demo (site/, MuJoCo WebAssembly 3.15).

Writes, per task, into site/public/sim/<task>/:

- scene.xml: the workspace scene exactly as the desktop builds it
  (build_human_spec with the task's props, written with MjSpec.to_xml), plus
  two inactive welds,
  <side>_web_drive, that tie each wrist to its goal mocap body. The browser's
  keyboard mode drives the arms through those welds instead of porting
  HumanArmController; replay sets qpos directly and leaves them off. Welds
  add no degrees of freedom, so nq and the qpos layout match recorded
  episodes of the same task.
- meta.json: what the browser needs by name or index: the task's steps and
  target geometry, hand actuators with open/closed fist values, contact geom
  groups for the grasp assist, and the weld ids.

Mesh and texture files are shared by all tasks in site/public/sim/assets/, named
by content hash and gzipped (the browser inflates them into MuJoCo's virtual
file system). XML, not a compiled .mjb: a binary carries derived data (BVH,
hull graphs) that made it 20-50 MB per task; the browser compiles in a second.
Each export is checked by compiling it back in Python against the original.
Keep the site's @mujoco/mujoco at the same version as the Python package.
Third-party licenses for the shared assets: site/public/sim/licenses/.

    .venv/bin/python scripts/export_web_scene.py                 # default tasks
    .venv/bin/python scripts/export_web_scene.py --task cup_to_tray
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import tempfile
from pathlib import Path

import mujoco
import mujoco_menagerie as menagerie
import numpy as np

from arm_control import SIDES
from grasp_assist import (LOST_SECONDS, OFF_CLOSURE, ON_CLOSURE, SETTLE_CHANGE, SETTLE_SECONDS,
                          palm_name, weld_name)
from hand_retargeting import actuator_indices
from human_arms import HumanArmController, build_human_spec
from view_dual_arms import WORKSPACE_OPERATOR_VIEW, WORKSPACE_OVERVIEW, fist_targets
from workspace_scene import (PLATE_MARGIN, STACK_MARGIN, TABLE_TOP, TASKS, TRAY_CENTER, TRAY_FLOOR,
                             TRAY_HALF_EXTENTS, prop_footprint, task_held_objects, task_props, task_steps)

WEB_TASKS = ("set_the_table_real", "cup_to_tray", "sam_apple_to_plate")
SITE_SIM = Path(__file__).resolve().parents[2] / "site" / "public" / "sim"
# Finger groups, matching episode_recorder.ContactTables: thumb, four fingers, palm.
GROUPS = ("th", "ff", "mf", "rf", "lf")
GROUP_NAMES = ("thumb", "first", "middle", "ring", "little", "palm")


def drive_weld_name(side):
    return f"{side}_web_drive"


def build_spec(task):
    spec = build_human_spec(workspace=True, props=task_props(task))
    for side in SIDES:
        # Wrist frame = goal frame (relative pose identity); torque scale 1.
        spec.add_equality(name=drive_weld_name(side), type=mujoco.mjtEq.mjEQ_WELD,
            objtype=mujoco.mjtObj.mjOBJ_BODY, name1=f"{side}_goal", name2=f"{side}_wrist",
            active=False, data=[0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1], solref=[.02, 1])
    return spec


def source_path(name):
    """Absolute path of a file= in the scene XML (Menagerie hand meshes are relative)."""
    path = Path(name)
    return path if path.is_absolute() else menagerie.get("shadow_hand").path() / "assets" / path


def write_assets(xml, assets_dir):
    """Copy every referenced file into assets_dir (hash-named, gzipped); rewrite the XML."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    names = {}
    for original in sorted(set(re.findall(r'file="([^"]+)"', xml))):
        data = source_path(original).read_bytes()
        name = f"{hashlib.sha256(data).hexdigest()[:12]}_{Path(original).name}"
        target = assets_dir / f"{name}.gz"
        if not target.exists():
            target.write_bytes(gzip.compress(data, 9, mtime=0))
        names[original] = name
    xml = re.sub(r'file="([^"]+)"', lambda m: f'file="{names[m.group(1)]}"', xml)
    return xml, sorted(names.values())


def compile_export(xml, names, assets_dir):
    """Compile the exported XML from its own files, as the browser will."""
    with tempfile.TemporaryDirectory() as tmp:
        for name in names:
            (Path(tmp) / name).write_bytes(gzip.decompress((assets_dir / f"{name}.gz").read_bytes()))
        (Path(tmp) / "scene.xml").write_text(xml)
        return mujoco.MjModel.from_xml_path(str(Path(tmp) / "scene.xml"))


def hand_group(model, body_id, side):
    """Contact group of a hand body, or None if the body is not part of that hand."""
    prefix = f"{side}_{side[0]}h_"
    name = model.body(body_id).name
    if not name.startswith(prefix):
        return None
    part = name[len(prefix):].lower()
    for index, group in enumerate(GROUPS):
        if part.startswith(group):
            return index
    return len(GROUPS)   # palm and anything else on the hand


def target_spec(step):
    """How the browser's live check decides a step's object is on its target."""
    spec = TASKS[step]
    target = spec["target"]
    if target == "tray":
        return {"kind": "box", "body": None, "center": [float(TRAY_CENTER[0]), float(TRAY_CENTER[1])],
                "half": [float(h) for h in TRAY_HALF_EXTENTS], "margin": PLATE_MARGIN,
                "top": TABLE_TOP + TRAY_FLOOR}
    shape, size = prop_footprint(target)
    margin = STACK_MARGIN if shape == "box" else PLATE_MARGIN
    if shape == "box":
        return {"kind": "box", "body": target, "half": [float(s) for s in size], "margin": margin}
    return {"kind": "round", "body": target, "radius": float(size), "margin": margin}


def meta(model, task):
    hands = {side: actuator_indices(model, side, include_wrist=False) for side in SIDES}
    held = task_held_objects(task)
    targets = [target_spec(step)["body"] for step in task_steps(task) if target_spec(step)["body"]]
    fist = {}
    for side in SIDES:
        closed = fist_targets(hands[side], True)
        fist[side] = [{"actuator": int(index), "name": name,
                       "closed": float(np.clip(closed.get(name, 0.0), *model.actuator_ctrlrange[index]))}
                      for name, index in hands[side].items()]
    geoms = {side: {} for side in SIDES}
    for geom in range(model.ngeom):
        for side in SIDES:
            group = hand_group(model, int(model.geom_bodyid[geom]), side)
            if group is not None:
                geoms[side][geom] = group
    # The desktop's home pose: relaxed mirrored elbows, palms down (HumanArmController.reset).
    data = mujoco.MjData(model)
    HumanArmController(model, data)
    return {
        "task": task,
        "home_qpos": [round(float(v), 7) for v in data.qpos],
        "home_ctrl": [round(float(v), 7) for v in data.ctrl],
        "cameras": {name: {"lookat": list(view["lookat"]), "distance": view["distance"],
                           "azimuth": view["azimuth"], "elevation": view["elevation"]}
                    for name, view in (("operator", WORKSPACE_OPERATOR_VIEW), ("overview", WORKSPACE_OVERVIEW))},
        # Keyboard mode, as in view_dual_arms.py: per key press, and FingerTransition's durations.
        "keyboard": {"move": .015, "rotate_deg": 5, "close_seconds": .9, "open_seconds": 1.3},
        "mujoco": mujoco.__version__,
        "nq": int(model.nq), "nv": int(model.nv), "nu": int(model.nu),
        "timestep": float(model.opt.timestep),
        "joint_names": [model.joint(i).name for i in range(model.njnt)],
        "steps": [{"name": step, "object": TASKS[step]["object"], "upright": TASKS[step]["upright"],
                   "target": target_spec(step)} for step in task_steps(task)],
        "held_objects": held,
        "sides": {side: {
            "goal_mocap": int(model.body(f"{side}_goal").mocapid[0]),
            "wrist_body": int(model.body(f"{side}_wrist").id),
            "palm_body": int(model.body(palm_name(side)).id),
            "drive_weld": int(model.equality(drive_weld_name(side)).id),
            "elbow_actuator": int(model.actuator(f"{side}_elbow_position").id),
            "elbow_qpos": int(model.jnt_qposadr[model.joint(f"{side}_elbow_hinge").id]),
            "fist": fist[side],
            "assist_welds": {obj: int(model.equality(weld_name(side, obj)).id) for obj in held},
            "hand_geoms": {str(g): group for g, group in geoms[side].items()},
        } for side in SIDES},
        "objects": {obj: int(model.body(obj).id) for obj in dict.fromkeys(held + targets)},
        "contact_groups": list(GROUP_NAMES),
        "assist": {"on_closure": ON_CLOSURE, "off_closure": OFF_CLOSURE, "lost_seconds": LOST_SECONDS,
                   "settle_seconds": SETTLE_SECONDS, "settle_change": SETTLE_CHANGE},
    }


def export(task, out_root=SITE_SIM):
    spec = build_spec(task)
    model = spec.compile()
    out_root = Path(out_root)
    xml, names = write_assets(spec.to_xml(), out_root / "assets")
    exported = compile_export(xml, names, out_root / "assets")
    sizes = ("nq", "nv", "nu", "nbody", "ngeom", "nmesh", "ntex", "neq", "nmeshvert")
    mismatch = [k for k in sizes if getattr(exported, k) != getattr(model, k)]
    if mismatch or not np.allclose(exported.qpos0, model.qpos0):
        raise SystemExit(f"{task}: exported scene differs from the desktop model: {mismatch or 'qpos0'}")
    out = out_root / task
    out.mkdir(parents=True, exist_ok=True)
    (out / "scene.xml").write_text(xml)
    info = meta(model, task)
    info["assets"] = names
    (out / "meta.json").write_text(json.dumps(info, indent=1) + "\n")
    size = sum((out_root / "assets" / f"{n}.gz").stat().st_size for n in names) / 1e6
    print(f"{task}: nq={model.nq} nu={model.nu} neq={model.neq}, {len(names)} files "
          f"({size:.1f} MB gzipped) -> {out}", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--task", action="append", choices=sorted(TASKS),
                        help="Task to export (repeatable); default: the showcase tasks")
    parser.add_argument("--out", default=str(SITE_SIM), help="Output root (default: site/public/sim)")
    args = parser.parse_args()
    for task in args.task or WEB_TASKS:
        export(task, args.out)


if __name__ == "__main__":
    main()
