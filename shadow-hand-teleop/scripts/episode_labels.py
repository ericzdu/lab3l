"""Heuristic success and phase labels for recorded pick-and-place episodes.

The task (metadata.task, see workspace_scene.TASKS) names the object being
moved and its target. Internally the code keeps the original cup-to-tray
names: "cup" is the task's object and "tray" its target, so cup_to_tray
episodes label exactly as before. A task with steps (set_the_table) is split
into one stretch per step, each labeled as that single task; see label_steps.
A task with an "articulation" (open_drawer, close_drawer) is labeled by
label_articulated: reach, grasp, actuate (the joint moving toward the goal
under the hand), release and retreat, scored on the final joint value.

label_episode() is a pure function of the recorded arrays and metadata: no
MuJoCo stepping, so it is fast, testable with synthetic data and re-runnable
on old episodes when the thresholds below are recalibrated. The thresholds
and confidence scores are hand-chosen heuristics, not learned or validated
against human labels yet; every factor is stored so the team can retune it.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

import workspace_scene
from workspace_scene import (DRAWER_MARGIN, DRAWER_REST_TOLERANCE, PLATE_MARGIN, PROPS, STACK_MARGIN,
                             TASKS, TRAY_HALF_EXTENTS,
                             TRAY_RIM_THICKNESS, object_half_height, prop_footprint, task_spec,
                             task_steps)


LABELER_VERSION = "2"
# New phases go at the END so stored phase arrays keep their meaning.
PHASES = ("idle", "reach", "grasp", "lift", "transport", "place", "release", "retreat", "recover",
          "actuate")
IDLE, REACH, GRASP, LIFT, TRANSPORT, PLACE, RELEASE, RETREAT, RECOVER, ACTUATE = range(len(PHASES))
SIDES = ("left", "right")
FAILURE_ORDER = ("never_touched", "never_lifted", "dropped_outside_tray", "tipped_over",
                 "not_in_tray", "not_released", "not_settled", "too_short")
BOUNDARY_WINDOW = .2   # s; flicker search around a segment boundary
MARGIN_WINDOW = .1     # s; margin averaging after a threshold boundary
# Articulated tasks (drawer). Kept out of LabelConfig so pick-and-place labels
# (whose saved config is asdict(LabelConfig)) stay byte-identical; they are
# added to the saved config of articulated episodes only.
ARTICULATED_FAILURE_ORDER = ("never_touched", "not_opened", "not_closed", "not_released",
                             "not_settled", "too_short")
# Ordered compound tasks (block_in_drawer: open, put the block in, close).
COMPOUND_FAILURE_ORDER = ("never_touched", "drawer_not_opened", "block_not_in_drawer", "drawer_not_closed",
                          "block_fell_out", "not_released", "not_settled", "too_short")
ARTICULATION_CONFIG = {
    "actuate_speed": .01,        # m/s joint speed toward the goal
    "joint_settle_speed": .01,   # m/s |joint speed| in the final window
    "hook_fingers": 2,           # non-thumb finger groups on the handle = a hook grasp
    "hand_reach": .15,           # m from the wrist along the fingers: where the hand acts
}


@dataclass(frozen=True)
class LabelConfig:
    """Every threshold the labeler uses; saved with the labels."""
    lift_height: float = 0.010        # m above the cup's resting height on the table
    settle_window: float = 0.5        # s at end of episode
    settle_lin_speed: float = 0.02    # m/s
    settle_ang_speed: float = 0.5     # rad/s
    upright_max_deg: float = 25.0
    debounce: float = 0.10            # s; minimum duration for a contact/support state change
    drop_min_fall: float = 0.02       # m of descent while unsupported & untouched
    reach_speed: float = 0.05         # m/s wrist speed toward cup
    transport_speed: float = 0.05     # m/s horizontal cup speed
    transport_distance: float = 0.03  # m horizontal displacement from lift-off
    retreat_distance: float = 0.03    # m wrist moves away from cup after release
    retreat_time: float = 0.3         # s after release
    tip_over_deg: float = 60.0
    bimanual_min: float = 0.3         # s of simultaneous two-hand opposition
    min_duration: float = 1.0         # s; shorter episodes are too_short
    drop_in_window: float = 1.0       # s; let go in the air, cup lands in the tray within this


# -- loading / writing ----------------------------------------------------------
NEEDED = ("time/sim", "robot/wrist_pos", "input/fresh", "scene/cup_pose", "scene/cup_linvel",
          "scene/cup_angvel", "contacts/hand_cup", "contacts/arm_cup", "contacts/cup_table",
          "contacts/cup_tray", "contacts/hand_hand")


def articulation_of(metadata):
    """The episode's open/close articulation spec (metadata.scene, else TASKS), with "range"; or None."""
    stored = ((metadata or {}).get("scene") or {}).get("articulation")
    if stored and "goal" in stored:
        return stored
    if stored:   # a scene joint only (block_to_drawer's drawer): not an open/close task
        return None
    spec = workspace_scene.task_articulation((metadata or {}).get("task"))
    if spec is None:
        return None
    return {**spec, "range": list(workspace_scene.articulation_range(spec)),
            "handle_offset": list(workspace_scene.handle_offset(spec["prop"]))}


def needed(metadata):
    """Datasets label_episode reads for this episode's task (NEEDED for the cup)."""
    task = (metadata or {}).get("task")
    if len(task_steps(task)) > 1:
        keys = []
        for step in task_steps(task):
            keys += [key for key in needed(step_metadata(metadata, step)) if key not in keys]
        return keys
    articulation = articulation_of(metadata)
    if articulation is not None:
        prop, joint = articulation["prop"], articulation["joint"]
        return ["time/sim", "robot/wrist_pos", "robot/wrist_quat", "input/fresh", f"scene/{prop}_pose",
                f"contacts/hand_{prop}", f"contacts/arm_{prop}", f"contacts/hand_{prop}_handle",
                f"scene/joint/{joint}_pos", f"scene/joint/{joint}_vel"]
    spec = task_spec(task)
    obj, target = spec["object"], spec["target"]
    keys = [key.replace("cup", obj).replace("tray", target) if key.startswith(("scene/", "contacts/"))
            and key != "contacts/hand_hand" else key for key in NEEDED]
    if target in PROPS:
        keys.append(f"scene/{target}_pose")   # a free target (plate) can move
    return keys


def step_metadata(metadata, step):
    """Metadata for labeling one step of a task with steps as that single task.

    A compound task's scene stores the articulation of its first articulated
    step (block_in_drawer: open_drawer's). Each step gets its own: an
    open/close step its TASKS spec over the stored range, xy and handle
    offset; a pick-and-place step none (it is scored as pick-and-place).
    Unchanged for tasks whose scene has no articulation (set_the_table).
    """
    metadata = {**(metadata or {}), "task": step}
    scene = dict(metadata.get("scene") or {})
    stored = scene.get("articulation")
    if stored is None:
        return metadata
    own = workspace_scene.task_articulation(step)
    if own is None:
        scene.pop("articulation")
    else:
        scene["articulation"] = {**stored, **own}
    metadata["scene"] = scene
    return metadata


def scene_geometry(metadata):
    """Prop positions an episode was recorded with, from metadata.scene.

    Each of table_top / cup_start / tray_center falls back only when missing:
    to the version-1 layout if the episode has no scene_version (recorded
    before it existed), else to the current workspace_scene constants. Cup
    and tray sizes have not changed between scene versions.
    """
    scene = (metadata or {}).get("scene") or {}
    version = int(scene.get("scene_version", 1))
    if version == 1:
        defaults = workspace_scene.SCENE_V1
    else:
        defaults = {"table_top": workspace_scene.TABLE_TOP,
                    "cup_start": workspace_scene.CUP_START,
                    "tray_center": workspace_scene.TRAY_CENTER}
    value = lambda key: scene[key] if scene.get(key) is not None else defaults[key]
    return {"scene_version": version, "table_top": float(value("table_top")),
            "cup_start": np.asarray(value("cup_start"), dtype=float),
            "tray_center": np.asarray(value("tray_center"), dtype=float)[:2]}


def episode_path(path):
    path = Path(path)
    return path / "episode.h5" if path.is_dir() else path


def load_episode(path):
    """(arrays, metadata) for label_episode from an episode.h5 or its folder."""
    import h5py
    with h5py.File(episode_path(path), "r") as file:
        if file.attrs.get("schema") != "lab3l.episode":
            raise ValueError(f"{path} is not a lab3l.episode file")
        metadata = json.loads(file.attrs["metadata"])
        arrays = {name: file[name][...] for name in needed(metadata)}
    return arrays, metadata


def labels_json(labels):
    """JSON-safe part of the labels stored in episode.json / metadata."""
    return {key: labels[key] for key in ("labeler_version", "created_utc", "config", "outcome",
                                         "segments", "events")}


def write_labels(path, labels):
    """Replace labels/ in episode.h5 and labels in its metadata + episode.json.

    created_utc is kept when the labels are otherwise unchanged, so labeling
    twice is idempotent.
    """
    import h5py
    path = episode_path(path)
    with h5py.File(path, "a") as file:
        metadata = json.loads(file.attrs["metadata"])
        summary = labels_json(labels)
        previous = metadata.get("labels")
        if previous and {**previous, "created_utc": None} == {**json.loads(json.dumps(summary)),
                                                              "created_utc": None}:
            summary["created_utc"] = labels["created_utc"] = previous["created_utc"]
        if "labels" in file:
            del file["labels"]
        group = file.create_group("labels")
        phase = group.create_dataset("phase", data=labels["phase"].astype(np.int8), compression="gzip")
        phase.attrs["names"] = json.dumps(list(PHASES))
        for name in ("segments", "events", "outcome", "config"):
            group.attrs[name] = json.dumps(labels[name])
        group.attrs["labeler_version"] = labels["labeler_version"]
        group.attrs["created_utc"] = labels["created_utc"]
        metadata["labels"] = summary
        file.attrs["metadata"] = json.dumps(metadata)
    path.with_name("episode.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


# -- signal helpers -----------------------------------------------------------------
def debounce(raw, t, window):
    """Accept a state change only if the new value holds for >= window seconds.

    Accepted changes keep their raw onset time; shorter runs are absorbed
    into the surrounding state. The first sample's value is the initial state.
    """
    raw = np.asarray(raw, dtype=bool)
    out = np.empty_like(raw)
    if not len(raw):
        return out
    starts = np.r_[0, np.flatnonzero(raw[1:] != raw[:-1]) + 1]
    step = t[-1] - t[-2] if len(t) > 1 else 0.
    ends_t = np.r_[t[starts[1:]], t[-1] + step]
    state = raw[0]
    for start, end, end_t in zip(starts, np.r_[starts[1:], len(raw)], ends_t):
        if raw[start] != state and end_t - t[start] >= window - 1e-9:
            state = raw[start]
        out[start:end] = state
    return out


def rising(signal):
    signal = np.asarray(signal, dtype=bool)
    return np.flatnonzero(signal & ~np.r_[False, signal[:-1]])


def falling(signal):
    signal = np.asarray(signal, dtype=bool)
    return np.flatnonzero(~signal & np.r_[False, signal[:-1]])


def tilt_degrees(quat):
    """Angle between the cup's local +z and world +z (wxyz quaternions)."""
    x, y = quat[:, 1], quat[:, 2]
    norm = np.sum(quat ** 2, axis=1)
    return np.rad2deg(np.arccos(np.clip(1 - 2 * (x * x + y * y) / np.maximum(norm, 1e-12), -1, 1)))


def ratio_margin(signal, threshold):
    return np.minimum(1., np.abs(np.asarray(signal, dtype=float) - threshold) / threshold)


def travel_margin(value, threshold, low, high):
    """Margin of a joint value against a threshold inside its range [low, high].

    ratio_margin divides by the threshold itself, which suits open-ended
    quantities (speeds, heights) but not a bounded joint: a drawer opened to
    0.116 of 0.12 m sits near the end of its travel, yet |x - t| / t scores
    it 0.38 against a 0.084 m threshold. Here the distance past the threshold
    is divided by the room on that side of it: (x - t) / (high - t) above
    the threshold, (t - x) / (t - low) below it. That serves both "at least"
    criteria (opened: passing above) and "at most" ones (closed: passing
    below). A joint at the far end of its range scores 1 and one just past
    the threshold scores near 0. Clipped to [0, 1].
    """
    value = float(value)
    room = high - threshold if value >= threshold else threshold - low
    return float(np.clip(abs(value - threshold) / max(room, 1e-12), 0., 1.))


class Signals:
    """Raw and debounced per-sample signals derived from recorded arrays."""
    def __init__(self, arrays, metadata, cfg):
        self.cfg = cfg
        spec = self.spec = task_spec(metadata.get("task"))
        obj, target = self.object, self.target = spec["object"], spec["target"]
        t = self.t = np.asarray(arrays["time/sim"], dtype=float)
        self.n = len(t)
        hand_cup = np.asarray(arrays[f"contacts/hand_{obj}"], dtype=bool)
        arm_cup = np.asarray(arrays[f"contacts/arm_{obj}"], dtype=bool)
        d = lambda raw: debounce(raw, t, cfg.debounce)
        self.touch_raw = hand_cup.any(axis=2) | arm_cup
        self.touch = np.column_stack([d(self.touch_raw[:, s]) for s in range(2)])
        self.opposition_raw = hand_cup[:, :, 0] & hand_cup[:, :, 1:6].any(axis=2)
        self.opposition = np.column_stack([d(self.opposition_raw[:, s]) for s in range(2)])
        self.table_raw = np.asarray(arrays[f"contacts/{obj}_table"], dtype=bool)
        self.tray_raw = np.asarray(arrays[f"contacts/{obj}_{target}"], dtype=bool)
        self.table, self.tray = d(self.table_raw), d(self.tray_raw)
        self.supported_raw = self.table_raw | self.tray_raw
        self.supported = d(self.supported_raw)
        pose = np.asarray(arrays[f"scene/{obj}_pose"], dtype=float)
        self.cup = pose[:, :3]
        scene = scene_geometry(metadata)
        rest = scene["table_top"] + object_half_height(obj)
        self.height = self.cup[:, 2] - rest
        self.lifted_raw = ~self.supported_raw & (self.height > cfg.lift_height)
        self.lifted = d(self.lifted_raw)
        self.tilt = tilt_degrees(pose[:, 3:7])
        self.tipped = d(self.tilt > cfg.tip_over_deg)
        linvel = np.asarray(arrays[f"scene/{obj}_linvel"], dtype=float)
        self.lin_speed = np.linalg.norm(linvel, axis=1)
        self.ang_speed = np.linalg.norm(np.asarray(arrays[f"scene/{obj}_angvel"], dtype=float), axis=1)
        self.h_speed = np.linalg.norm(linvel[:, :2], axis=1)
        self.hand_hand = d(np.asarray(arrays["contacts/hand_hand"], dtype=bool))
        self.wrist = np.asarray(arrays["robot/wrist_pos"], dtype=float)
        self.fresh = np.asarray(arrays["input/fresh"], dtype=bool)
        self.live = metadata.get("source") == "live"
        if target == "tray":
            self.tray_offset = np.abs(self.cup[:, :2] - scene["tray_center"])
            self.tray_bounds = np.asarray(TRAY_HALF_EXTENTS) - TRAY_RIM_THICKNESS
        elif workspace_scene.is_articulated(target):
            # Inside a drawer: in the drawer body's frame (so it moves with the
            # drawer), the centre at least DRAWER_MARGIN inside the inner walls
            # and resting on the bottom (at most DRAWER_REST_TOLERANCE above).
            pose = np.asarray(arrays[f"scene/{target}_pose"], dtype=float)
            w, x, y, z = pose[:, 3:7].T
            # Rows of R^T (world -> body), R from the body's wxyz quaternion.
            rt = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], -1),
                           np.stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], -1),
                           np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)], 1)
            local = np.einsum("nij,nj->ni", rt, self.cup - pose[:, :3])
            center, half = workspace_scene.drawer_interior(target)
            rest = center + [0, 0, object_half_height(obj)]
            self.tray_offset = np.abs(local - rest)
            self.tray_bounds = np.r_[half[:2] - DRAWER_MARGIN, DRAWER_REST_TOLERANCE]
            # Confidence: a block resting on the bottom can sit against a wall
            # (its centre half its width inside it) and be fully in, so the x/y
            # margin is measured over the room between that and the bound
            # (half width - DRAWER_MARGIN), not over the whole half-drawer.
            footprint = prop_footprint(obj)
            object_half = min(footprint[1]) if footprint[0] == "box" else footprint[1]
            self.tray_room = np.r_[np.full(2, max(object_half - DRAWER_MARGIN, 1e-3)), DRAWER_REST_TOLERANCE]
        elif prop_footprint(target)[0] == "box":
            # Block target: offset in the block's own (yawed) frame, inside its top face.
            pose = np.asarray(arrays[f"scene/{target}_pose"], dtype=float)
            w, x, y, z = pose[:, 3:7].T
            yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            dx, dy = (self.cup[:, :2] - pose[:, :2]).T
            c, s = np.cos(yaw), np.sin(yaw)
            self.tray_offset = np.abs(np.column_stack([c * dx + s * dy, -s * dx + c * dy]))
            self.tray_bounds = np.asarray(prop_footprint(target)[1]) - STACK_MARGIN
        else:
            # Round free target: radial distance from its recorded centre,
            # duplicated so the tray's per-axis (x, y) checks apply unchanged.
            center = np.asarray(arrays[f"scene/{target}_pose"], dtype=float)[:, :2]
            radial = np.linalg.norm(self.cup[:, :2] - center, axis=1)
            self.tray_offset = np.column_stack([radial, radial])
            self.tray_bounds = np.full(2, prop_footprint(target)[1] - PLATE_MARGIN)

    def window(self, start, seconds):
        """Sample indices in [t[start], t[start] + seconds]."""
        end = np.searchsorted(self.t, self.t[start] + seconds + 1e-9, side="right")
        return np.arange(start, max(start + 1, end))

    def fresh_fraction(self, indices, side):
        if not self.live or not len(indices):
            return 1.
        return float(self.fresh[indices, side].mean())


def free_fall_drops(sig):
    """Drop events: unsupported and untouched >= debounce while falling >= drop_min_fall."""
    cfg = sig.cfg
    free = ~sig.supported_raw & ~sig.touch_raw.any(axis=1)
    drops = []
    for start in rising(free):
        end = start
        while end < sig.n and free[end]:
            end += 1
        if sig.t[end - 1] - sig.t[start] < cfg.debounce - 1e-9 and end < sig.n:
            continue
        z = sig.cup[start:end, 2]
        fall = float(np.max(np.maximum.accumulate(z) - z)) if len(z) else 0.
        if fall < cfg.drop_min_fall:
            continue
        landing = "none"
        if end < sig.n:
            landing = "tray" if sig.tray_raw[end] else "table" if sig.table_raw[end] else "other"
        drops.append(dict(sample=int(start), fall=fall, landed=landing))
    return drops


# -- phases ---------------------------------------------------------------------------
def lands_in_tray(sig, active, i):
    """After the active hand lets go at sample i, does the cup land in the tray untouched?

    Looks ahead up to drop_in_window seconds for the first support contact
    or re-touch. A drop-in placement is a release, not a drop or a failure.
    Returns (landing sample, fall in metres) or None.
    """
    cfg = sig.cfg
    stop = np.searchsorted(sig.t, sig.t[i] + cfg.drop_in_window + 1e-9, side="right")
    for j in range(i, min(stop, sig.n)):
        if sig.touch_raw[j, active]:
            return None
        if sig.supported_raw[j]:
            if sig.tray_raw[j] and not sig.table_raw[j]:
                return j, float(max(0., sig.cup[i, 2] - sig.cup[j, 2]))
            return None
    return None


def segment_phases(sig, active, drops):
    """Per-sample phase codes and boundary causes from the state machine.

    Labeler v2: a grasp needs thumb + finger opposition (or the cup actually
    lifting); a touch without it is still reaching (fumbling). Letting go
    above the tray and the cup landing in it is a release ("drop_in"). After
    a release, touches without opposition are adjustments, not new grasps.
    Every re-entry into grasp after the first counts as a regrasp.
    """
    cfg, n, t = sig.cfg, sig.n, sig.t
    a = active
    phase = np.zeros(n, dtype=np.int8)
    transitions = []  # (sample, new phase, cause)
    drop_at = {d["sample"]: d for d in drops}
    toward = np.zeros(n)
    if n > 1:
        velocity = np.gradient(sig.wrist[:, a], t, axis=0)
        offset = sig.cup - sig.wrist[:, a]
        direction = offset / np.maximum(np.linalg.norm(offset, axis=1, keepdims=True), 1e-9)
        toward = np.sum(velocity * direction, axis=1)
    sig.toward = toward
    reaching = debounce(toward > cfg.reach_speed, t, cfg.debounce)
    touch = sig.touch[:, a]
    opposition = sig.opposition[:, a]
    opposition_onsets = set(rising(opposition).tolist())
    lifted_seen = False
    state, lift_xy, release_index, release_distance = IDLE, None, None, None
    drop_ins = []  # (release sample, landing sample, fall)
    grasp_entries = 0

    def go(i, new, cause):
        nonlocal state, grasp_entries
        if new != state:
            if new == GRASP:
                grasp_entries += 1
            transitions.append((i, new, cause))
            state = new

    for i in range(n):
        distance = np.linalg.norm(sig.cup[i] - sig.wrist[i, a])
        table_again = lifted_seen and sig.table[i] and not sig.table[i - 1]
        lifted_seen |= bool(sig.lifted[i])
        landing = (lands_in_tray(sig, a, i)
                   if state in (LIFT, TRANSPORT) and not touch[i] else None)
        if landing is not None:
            drop_ins.append((i, *landing))
            go(i, RELEASE, "drop_in")
        elif (i in drop_at and state != RECOVER
              and not (drop_at[i]["landed"] == "tray" and state in (RELEASE, RETREAT))):
            go(i, RECOVER, "drop")
        elif table_again and state != RECOVER:
            go(i, RECOVER, "table_contact")
        elif state == IDLE:
            if opposition[i] or (touch[i] and sig.lifted[i]):
                go(i, GRASP, "opposition")
            elif touch[i]:
                go(i, REACH, "touch")
            elif reaching[i]:
                go(i, REACH, "reach_speed")
        elif state == REACH:
            if opposition[i] or (touch[i] and sig.lifted[i]):
                go(i, GRASP, "opposition")
        elif state == GRASP:
            if sig.lifted[i]:
                go(i, LIFT, "lifted")
            elif not touch[i]:
                go(i, REACH, "touch")
        elif state == LIFT:
            moved = np.linalg.norm(sig.cup[i, :2] - lift_xy) > cfg.transport_distance
            if sig.tray[i] and touch[i]:
                go(i, PLACE, "tray_contact")
            elif sig.h_speed[i] > cfg.transport_speed or moved:
                go(i, TRANSPORT, "transport_distance" if moved else "transport_speed")
        elif state == TRANSPORT:
            if sig.tray[i] and touch[i]:
                go(i, PLACE, "tray_contact")
        elif state == PLACE:
            if not touch[i] and sig.tray[i]:
                go(i, RELEASE, "touch")
            elif sig.lifted[i]:
                go(i, LIFT, "lifted")
        elif state in (RELEASE, RETREAT):
            if i in opposition_onsets or (touch[i] and sig.lifted[i]):
                go(i, GRASP, "opposition")
            elif state == RELEASE and distance - release_distance > cfg.retreat_distance:
                go(i, RETREAT, "retreat_distance")
            elif state == RELEASE and t[i] - t[release_index] >= cfg.retreat_time:
                go(i, RETREAT, "retreat_time")
        elif state == RECOVER:
            if touch[i] and sig.lifted[i]:
                go(i, LIFT, "lifted")
            elif i in opposition_onsets:
                go(i, GRASP, "opposition")
        if transitions and transitions[-1][0] == i:
            if state == LIFT:
                lift_xy = sig.cup[i, :2].copy()
            elif state == RELEASE:
                release_index, release_distance = i, distance
        phase[i] = state
    sig.drop_ins = drop_ins
    return phase, transitions, max(0, grasp_entries - 1)


CONTACT_CAUSES = {"touch": "touch", "tray_contact": "tray", "table_contact": "table",
                  "opposition": "opposition", "drop_in": "touch", "grip": "grip"}


def boundary_quality(sig, active, index, cause):
    """(flickers, margin) for a phase boundary caused by `cause` at `index`."""
    cfg, t = sig.cfg, sig.t
    if cause is None:
        return 0, 1.
    # Looked up lazily: articulated Signals have no tray/lift signals.
    raw = {"touch": lambda: sig.touch_raw[:, active], "tray": lambda: sig.tray_raw,
           "table": lambda: sig.table_raw, "opposition": lambda: sig.opposition_raw[:, active],
           "lifted": lambda: sig.lifted_raw,
           "drop": lambda: ~sig.supported_raw & ~sig.touch_raw.any(axis=1),
           "reach_speed": lambda: sig.toward > cfg.reach_speed,
           "transport_speed": lambda: sig.h_speed > cfg.transport_speed,
           "grip": lambda: sig.grip_raw[:, active],
           "actuate": lambda: sig.moving_raw}.get(CONTACT_CAUSES.get(cause, cause))
    raw = raw() if raw is not None else None
    flickers = 0
    if raw is not None:
        near = np.flatnonzero(np.abs(t - t[index]) <= BOUNDARY_WINDOW + 1e-9)
        toggles = int(np.count_nonzero(raw[near[1:]] != raw[near[:-1]])) if len(near) > 1 else 0
        flickers = max(0, toggles - 1)
    after = sig.window(index, MARGIN_WINDOW)
    margin = 1.
    if cause == "reach_speed":
        margin = ratio_margin(sig.toward[after], cfg.reach_speed).mean()
    elif cause == "lifted":
        margin = ratio_margin(sig.height[after], cfg.lift_height).mean()
    elif cause == "transport_speed":
        margin = ratio_margin(sig.h_speed[after], cfg.transport_speed).mean()
    elif cause == "actuate":
        margin = ratio_margin(sig.progress_speed[after], sig.actuate_speed).mean()
    elif cause == "drop":
        z = sig.cup[index:, 2]
        free = ~sig.supported_raw[index:]
        z = z[:np.argmin(free)] if not free.all() else z
        fall = float(np.max(np.maximum.accumulate(z) - z)) if len(z) else 0.
        margin = ratio_margin(fall, cfg.drop_min_fall)
    return flickers, float(margin)


def build_segments(sig, phase, transitions, active):
    starts = [0] + [i for i, _, _ in transitions if i > 0]
    causes = {i: cause for i, _, cause in transitions}
    segments = []
    for k, start in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else sig.n
        in_flicker, in_margin = boundary_quality(sig, active, start, causes.get(start))
        out_flicker = boundary_quality(sig, active, end, causes.get(end))[0] if end < sig.n else 0
        fresh = sig.fresh_fraction(np.arange(start, end), active)
        # Stability looks at both boundaries; margin at the one that opened
        # the segment (the 0.1 s after it lies inside the segment).
        stability = 1 / (1 + in_flicker + out_flicker)
        margin = in_margin
        code = int(phase[start])
        segments.append({
            "phase": PHASES[code], "side": None if code == IDLE else SIDES[active],
            "start_t": float(sig.t[start]), "end_t": float(sig.t[end] if end < sig.n else sig.t[-1]),
            "start_sample": int(start), "end_sample": int(end),
            "confidence": float(np.clip(fresh * stability * margin, 0, 1)),
            "fresh_frac": float(fresh), "stability": float(stability), "margin": float(margin),
            "start_cause": causes.get(start)})
    return segments


def label_events(sig, transitions, drops, active, phase):
    events = []

    def add(index, kind, side=None, **extra):
        events.append({"t": float(sig.t[index]), "sample": int(index), "kind": kind,
                       "side": side, **extra})

    any_touch = sig.touch.any(axis=1)
    if any_touch.any():
        index = int(np.argmax(any_touch))
        side = active if sig.touch[index, active] else 1 - active
        add(index, "first_touch", SIDES[side])
    for s, side in enumerate(SIDES):
        for i in rising(sig.opposition[:, s]):
            add(i, "grasp_opposition_start", side)
        for i in falling(sig.opposition[:, s]):
            add(i, "grasp_opposition_end", side)
    for i in rising(sig.lifted):
        add(i, "lift_off", SIDES[active])
    for i in rising(sig.tray):
        add(i, f"{sig.target}_contact")
    for drop in drops:
        add(drop["sample"], "drop", None, fall=drop["fall"], landed=drop["landed"])
    for i in rising(sig.tipped):
        add(i, "tip_over")
    for i in rising(sig.hand_hand):
        add(i, "hand_hand_contact")
    grasps = 0
    for i, new, cause in transitions:
        if new == RELEASE:
            add(i, "release", SIDES[active], how="drop_in" if cause == "drop_in" else "placed")
        elif new == GRASP:
            grasps += 1
            if grasps > 1:
                add(i, "regrasp", SIDES[active])
    for release, landing, fall in getattr(sig, "drop_ins", []):
        add(landing, "drop_in", SIDES[active], fall=fall, released_at=float(sig.t[release]))
    after_release = np.isin(phase, (RELEASE, RETREAT))
    for i in rising(sig.touch[:, active]):
        if after_release[i] and not sig.opposition[i, active]:
            add(i, "post_release_touch", SIDES[active])
    events.sort(key=lambda event: (event["sample"], event["kind"]))
    return events


# -- outcome ------------------------------------------------------------------------
def renamed(name, sig):
    """Criterion / failure-reason name with the task's object and target in it."""
    return name.replace("tray", sig.target) if sig.target != "tray" else name


def cup_to_tray_outcome(sig, active, drops, segments):
    """Outcome for any TASKS entry ("cup"/"tray" = the task's object/target)."""
    cfg = sig.cfg
    duration = float(sig.t[-1] - sig.t[0]) if sig.n else 0.
    window = np.flatnonzero(sig.t >= sig.t[-1] - cfg.settle_window - 1e-9) if sig.n else np.array([], int)
    inside = np.all(sig.tray_offset[window] <= sig.tray_bounds, axis=1)
    criteria = {
        "in_tray": bool(len(window) and inside.all() and sig.tray[window].all()
                        and not sig.table[window].any()),
        "upright": bool(len(window) and sig.tilt[window].max() < cfg.upright_max_deg),
        "released": bool(len(window) and not sig.touch[window].any()),
        "settled": bool(len(window) and sig.lin_speed[window].max() < cfg.settle_lin_speed
                        and sig.ang_speed[window].max() < cfg.settle_ang_speed),
        "lifted_at_least_once": bool(sig.lifted.any()),
    }
    if not sig.spec["upright"]:
        del criteria["upright"]   # e.g. an apple or block: any side down is fine
    long_enough = duration >= max(cfg.min_duration, cfg.settle_window)
    margins = {"released": 1.}
    if len(window):
        bounds = np.asarray(sig.tray_bounds)
        room = getattr(sig, "tray_room", bounds)   # the bounds themselves, except in a drawer
        margins["in_tray"] = float(np.min(np.abs(bounds - sig.tray_offset[window]) / room).clip(0, 1))
        if "upright" in criteria:
            margins["upright"] = float(ratio_margin(sig.tilt[window].max(), cfg.upright_max_deg))
        margins["settled"] = float(min(ratio_margin(sig.lin_speed[window].max(), cfg.settle_lin_speed),
                                       ratio_margin(sig.ang_speed[window].max(), cfg.settle_ang_speed)))
    margins["lifted_at_least_once"] = float(ratio_margin(np.max(sig.height, initial=0.), cfg.lift_height))
    success = all(criteria.values()) and long_enough
    reason = None
    if not success:
        dropped_outside = any(drop["landed"] != "tray" for drop in drops)
        failing = {
            "never_touched": not sig.touch.any(),
            "never_lifted": not criteria["lifted_at_least_once"],
            "dropped_outside_tray": dropped_outside and not criteria["in_tray"],
            "tipped_over": not criteria.get("upright", True),
            "not_in_tray": not criteria["in_tray"],
            "not_released": not criteria["released"],
            "not_settled": not criteria["settled"],
            "too_short": not long_enough,
        }
        reason = renamed(next(name for name in FAILURE_ORDER if failing[name]), sig)
    fresh = sig.fresh_fraction(window, active)
    regrasps = max(0, sum(1 for segment in segments if segment["phase"] == "grasp") - 1)
    releases = [segment for segment in segments if segment["phase"] == "release"]
    placement = None
    if releases:
        placement = "dropped_in" if releases[-1].get("start_cause") == "drop_in" else "placed"
    both = sig.opposition.all(axis=1)
    longest = 0.
    for start in rising(both):
        end = start
        while end < sig.n and both[end]:
            end += 1
        longest = max(longest, float(sig.t[min(end, sig.n - 1)] - sig.t[start]))
    return {
        "outcome": "success" if success else "failure", "success": success,
        "failure_reason": reason,
        "criteria": {renamed(key, sig): value for key, value in criteria.items()},
        "margins": {renamed(key, sig): value for key, value in margins.items()},
        "confidence": float(np.clip(min(margins.values()) * fresh, 0, 1)),
        "settle_fresh_frac": float(fresh), "duration_s": duration,
        "active_side": SIDES[active], "bimanual": longest > cfg.bimanual_min,
        "regrasp_count": regrasps, "placement": placement,
    }


def label_episode(arrays, metadata, cfg=LabelConfig()):
    """Phase labels, events and outcome for one episode (pure; no file I/O)."""
    if len(task_steps(metadata.get("task"))) > 1:
        return label_steps(arrays, metadata, cfg)
    if articulation_of(metadata) is not None:
        return label_articulated(arrays, metadata, cfg)
    sig = Signals(arrays, metadata, cfg)
    if sig.n < 2:
        raise ValueError("Episode needs at least two samples to label")
    contact_time = sig.touch.sum(axis=0)
    active = 0 if contact_time[0] > contact_time[1] else 1  # ties -> right
    drops = free_fall_drops(sig)
    phase, transitions, _ = segment_phases(sig, active, drops)
    segments = build_segments(sig, phase, transitions, active)
    events = label_events(sig, transitions, drops, active, phase)
    if metadata.get("task") in TASKS:
        outcome = cup_to_tray_outcome(sig, active, drops, segments)
    else:
        outcome = {"outcome": "not_evaluated", "success": None, "failure_reason": None,
                   "criteria": {}, "confidence": None, "active_side": SIDES[active],
                   "bimanual": None,
                   "regrasp_count": sum(1 for e in events if e["kind"] == "regrasp")}
    return {
        "labeler_version": LABELER_VERSION, "config": asdict(cfg),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "phase": phase, "phase_names": list(PHASES), "segments": segments,
        "events": events, "outcome": outcome,
    }


def label_steps(arrays, metadata, cfg=LabelConfig()):
    """Labels for a task with steps, e.g. set_the_table = apple_to_plate, block_to_plate.

    The episode is cut into one stretch per step. The next step is whichever
    remaining object the hands touch first (so any order works). A step's
    stretch ends where the next step's reach starts, after its own retreat;
    each stretch is labeled as that single task, and segments and events get
    an "object" key. Each step's outcome is judged at the END of the episode
    (labeled from its stretch's start to the end), so knocking the apple off
    while placing the block fails the apple step. Success needs every step.
    A task marked "ordered" (block_in_drawer) is cut differently; see
    label_ordered_steps.
    """
    task, steps = metadata.get("task"), task_steps(metadata.get("task"))
    if TASKS.get(task, {}).get("ordered"):
        return label_ordered_steps(arrays, metadata, cfg)
    n = len(arrays["time/sim"])
    if n < 2:
        raise ValueError("Episode needs at least two samples to label")
    touched = {step: np.asarray(arrays[f"contacts/hand_{TASKS[step]['object']}"], bool).any(axis=(1, 2))
               | np.asarray(arrays[f"contacts/arm_{TASKS[step]['object']}"], bool).any(axis=1)
               for step in steps}

    def label_from(step, start):
        sliced = {key: value[start:] for key, value in arrays.items()}
        return label_episode(sliced, step_metadata(metadata, step), cfg)

    def first_touch(step, start):
        hits = np.flatnonzero(touched[step][start:])
        return start + int(hits[0]) if len(hits) else n

    remaining, start, lead = list(steps), 0, 0
    pieces, outcomes, order = [], {}, []
    while remaining:
        step = min(remaining, key=lambda s: (first_touch(s, start), steps.index(s)))
        remaining.remove(step)
        order.append(step)
        labels = label_from(step, start)
        outcomes[step] = labels["outcome"]
        end = n
        if remaining:
            retreat = np.flatnonzero(labels["phase"] == RETREAT)
            if len(retreat):
                handoff = start + int(retreat[0])
            else:   # never retreated: the next step starts when its object is touched
                handoff = min(first_touch(s, start) for s in remaining)
            if handoff < n:
                nxt = min(remaining, key=lambda s: (first_touch(s, handoff), steps.index(s)))
                upcoming = label_from(nxt, handoff)["phase"]
                active = np.flatnonzero(upcoming != IDLE)
                end = handoff + (int(active[0]) if len(active) else len(upcoming))
        pieces.append((step, start, max(end, start), labels))
        start = max(end, start)
        if start >= n:
            # Nothing left to label: later steps were never done.
            for step in remaining:
                outcomes[step] = label_from(step, max(0, n - 2))["outcome"]
                order.append(step)
            remaining = []

    phase, segments, events = stitch(arrays, pieces)

    criteria, margins, reason = {}, {}, None
    for step in steps:
        obj, outcome = TASKS[step]["object"], outcomes[step]
        criteria.update({f"{obj}_{key}": value for key, value in outcome["criteria"].items()})
        margins.update({f"{obj}_{key}": value for key, value in outcome.get("margins", {}).items()})
        if reason is None and not outcome["success"]:
            reason = f"{obj}_{outcome['failure_reason']}"
    success = all(outcomes[step]["success"] for step in steps)
    sides = [outcomes[step]["active_side"] for step in steps]
    outcome = {
        "outcome": "success" if success else "failure", "success": success,
        "failure_reason": reason, "criteria": criteria, "margins": margins,
        "confidence": float(min(outcomes[step]["confidence"] for step in steps)),
        "duration_s": float(arrays["time/sim"][-1] - arrays["time/sim"][0]),
        "active_side": max(set(sides), key=sides.count),
        "bimanual": any(outcomes[step]["bimanual"] for step in steps),
        "regrasp_count": sum(outcomes[step]["regrasp_count"] for step in steps),
        "order": order, "steps": {step: outcomes[step] for step in steps},
    }
    return {
        "labeler_version": LABELER_VERSION, "config": asdict(cfg),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "phase": phase, "phase_names": list(PHASES), "segments": segments,
        "events": events, "outcome": outcome,
    }


def stitch(arrays, pieces):
    """Phase array, segments and events of (step, begin, end, labels) stretches.

    Each stretch's labels (from labeling arrays[begin:]) are cut to its
    length and shifted to episode samples; segments and events get the
    step's "object" and "step".
    """
    n = len(arrays["time/sim"])
    phase = np.zeros(n, dtype=np.int8)
    segments, events = [], []
    for step, begin, end, labels in pieces:
        obj = workspace_scene.task_object(TASKS[step])
        length = end - begin
        phase[begin:end] = labels["phase"][:length]
        for segment in labels["segments"]:
            if segment["start_sample"] >= length:
                continue
            segment = {**segment, "object": obj, "step": step,
                       "start_sample": segment["start_sample"] + begin,
                       "end_sample": min(segment["end_sample"], length) + begin}
            segment["end_t"] = float(arrays["time/sim"][min(segment["end_sample"], n - 1)])
            segments.append(segment)
        events += [{**event, "object": obj, "step": step, "sample": event["sample"] + begin}
                   for event in labels["events"] if event["sample"] < length]

    return phase, segments, events


def step_goal(arrays, metadata, step, cfg):
    """(per-sample bool, signals): `step`'s own success condition holds (its goal,
    and at rest; debounced) and no hand or arm touches what it acts on (debounced)."""
    meta = step_metadata(metadata, step)
    if articulation_of(meta) is not None:
        sig = ArticulatedSignals(arrays, meta, cfg)
        raw = sig.q >= sig.open_threshold if sig.opens else sig.q <= sig.closed_tolerance
        raw &= np.abs(sig.qd) < ARTICULATION_CONFIG["joint_settle_speed"]
    else:
        sig = Signals(arrays, meta, cfg)
        raw = np.all(sig.tray_offset <= sig.tray_bounds, axis=1) & sig.tray_raw & ~sig.table_raw
        raw &= (sig.lin_speed < cfg.settle_lin_speed) & (sig.ang_speed < cfg.settle_ang_speed)
    return debounce(raw, sig.t, cfg.debounce) & ~sig.touch.any(axis=1), sig


def step_done(arrays, metadata, step, cfg):
    """End (exclusive) of the first cfg.settle_window over which `step` stays done and let go of; or None."""
    goal, sig = step_goal(arrays, metadata, step, cfg)
    for begin in rising(goal):
        # End just after the sample cfg.settle_window past `begin`, so a stretch
        # cut there has its whole final window inside the done period.
        end = int(np.searchsorted(sig.t, sig.t[begin] + cfg.settle_window - 1e-9)) + 1
        if end <= sig.n and goal[begin:end].all():
            return end
    return None


NOT_REACHED = {"outcome": "not_reached", "success": False, "failure_reason": "not_reached", "criteria": {},
               "margins": {}, "confidence": 0., "active_side": None, "bimanual": False, "regrasp_count": 0}


def label_ordered_steps(arrays, metadata, cfg=LabelConfig()):
    """Labels for an ordered task with steps: block_in_drawer = open_drawer,
    block_to_drawer, close_drawer.

    label_steps' "remaining object touched first" cannot cut this one: the
    drawer is touched in steps 1 and 3. Here step k's stretch runs from the
    end of step k-1 to where step k is done: its own success condition
    (opened; block inside the drawer; ...) has held, with no hand on what it
    acts on, for cfg.settle_window (the same 0.5 s the outcome is judged
    over), so each stretch labeled on its own ends in a stable success. The
    last step runs to the end. A step that is never done runs to the end too,
    and the later steps are "not_reached". Each stretch is labeled as its
    single task, as in label_steps; outcome["steps"] holds those per-step
    results and outcome["stretches"] their sample ranges.

    The episode's outcome is judged on the final state (COMPOUND_FAILURE_ORDER):
    the drawer closed, the block in it, released and settled. Confidence is
    the smallest final-state margin times tracking freshness, as elsewhere.
    """
    task, steps = metadata.get("task"), task_steps(metadata.get("task"))
    t = np.asarray(arrays["time/sim"], dtype=float)
    n = len(t)
    if n < 2:
        raise ValueError("Episode needs at least two samples to label")
    cut = lambda begin, end: {key: value[begin:end] for key, value in arrays.items()}
    start, pieces, outcomes, reached = 0, [], {}, {}
    for k, step in enumerate(steps):
        if n - start < 2:
            outcomes[step] = dict(NOT_REACHED)
            continue
        reached[step] = start
        end = n
        if k < len(steps) - 1:
            done = step_done(cut(start, n), metadata, step, cfg)
            end = n if done is None else start + max(done, 2)
        labels = label_episode(cut(start, end), step_metadata(metadata, step), cfg)
        outcomes[step] = labels["outcome"]
        pieces.append((step, start, end, labels))
        start = end
    phase, segments, events = stitch(arrays, pieces)

    # Final state: the block step and the last (close) step, each labeled from
    # where it started (the episode start if never reached) to the end.
    articulated = [step for step in steps if workspace_scene.task_articulation(step)]
    placing = [step for step in steps if not workspace_scene.task_articulation(step)]
    opening, closing = articulated[0], articulated[-1]
    final = {step: label_episode(cut(reached.get(step, 0), n), step_metadata(metadata, step), cfg)["outcome"]
             for step in (*placing, closing)}
    open_sig = ArticulatedSignals(arrays, step_metadata(metadata, opening), cfg)
    prop = open_sig.object
    criteria, margins = {}, {}
    # Final-state criteria only: how the block got in (lifted or not) is not scored.
    for step, outcome in final.items():
        name = workspace_scene.task_object(TASKS[step])
        criteria.update({f"{name}_{key}": value for key, value in outcome["criteria"].items()
                         if key != "lifted_at_least_once"})
        margins.update({f"{name}_{key}": value for key, value in outcome["margins"].items()
                        if key != "lifted_at_least_once"})
    duration = float(t[-1] - t[0])
    long_enough = duration >= max(cfg.min_duration, cfg.settle_window)
    success = all(criteria.values()) and long_enough
    reason = None
    if not success:
        touched = False
        for name in (prop, *(TASKS[step]["object"] for step in placing)):
            touched |= bool(np.asarray(arrays[f"contacts/hand_{name}"], bool).any()
                            or np.asarray(arrays[f"contacts/arm_{name}"], bool).any())
        in_now, ever_in = True, True
        for step in placing:
            obj, target = TASKS[step]["object"], TASKS[step]["target"]
            sig = Signals(arrays, step_metadata(metadata, step), cfg)
            inside = np.all(sig.tray_offset <= sig.tray_bounds, axis=1) & sig.tray_raw & ~sig.table_raw
            in_now &= bool(criteria[f"{obj}_in_{target}"])
            ever_in &= bool(debounce(inside, t, cfg.debounce).any())
        released = all(value for key, value in criteria.items() if key.endswith("_released"))
        settled = all(value for key, value in criteria.items() if key.endswith("_settled"))
        failing = {"never_touched": not touched,
                   "drawer_not_opened": open_sig.q.max() < open_sig.open_threshold,
                   "block_not_in_drawer": not in_now and not ever_in,
                   "drawer_not_closed": not criteria.get(f"{prop}_closed", True),
                   "block_fell_out": not in_now and ever_in,
                   "not_released": not released, "not_settled": not settled, "too_short": not long_enough}
        reason = next(name for name in COMPOUND_FAILURE_ORDER if failing[name])
    fresh = min(outcome.get("settle_fresh_frac", 1.) for outcome in final.values())
    sides = [outcomes[step]["active_side"] for step in steps if outcomes[step]["active_side"]]
    stretches = [{"step": step, "start_sample": int(begin), "end_sample": int(end),
                  "start_t": float(t[begin]), "end_t": float(t[min(end, n - 1)])}
                 for step, begin, end, _ in pieces]
    outcome = {
        "outcome": "success" if success else "failure", "success": success,
        "failure_reason": reason, "criteria": criteria, "margins": margins,
        "confidence": float(np.clip(min(margins.values()) * fresh, 0, 1)),
        "duration_s": duration,
        "active_side": max(set(sides), key=sides.count) if sides else SIDES[1],
        "bimanual": any(outcomes[step]["bimanual"] for step in steps),
        "regrasp_count": sum(outcomes[step]["regrasp_count"] for step in steps),
        "order": list(reached), "steps": outcomes, "stretches": stretches,
    }
    return {
        "labeler_version": LABELER_VERSION, "config": {**asdict(cfg), **ARTICULATION_CONFIG},
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "phase": phase, "phase_names": list(PHASES), "segments": segments,
        "events": events, "outcome": outcome,
    }

# -- articulated tasks (open_drawer / close_drawer) ---------------------------------------
class ArticulatedSignals:
    """Signals for an open/close task: hand contacts with the prop, and its joint."""
    def __init__(self, arrays, metadata, cfg):
        self.cfg = cfg
        art = self.articulation = articulation_of(metadata)
        prop, joint = art["prop"], art["joint"]
        self.object, self.target = prop, None
        t = self.t = np.asarray(arrays["time/sim"], dtype=float)
        self.n = len(t)
        d = lambda raw: debounce(raw, t, cfg.debounce)
        hand = np.asarray(arrays[f"contacts/hand_{prop}"], dtype=bool)
        arm = np.asarray(arrays[f"contacts/arm_{prop}"], dtype=bool)
        handle = np.asarray(arrays.get(f"contacts/hand_{prop}_handle", hand), dtype=bool)
        self.touch_raw = hand.any(axis=2) | arm
        self.touch = np.column_stack([d(self.touch_raw[:, s]) for s in range(2)])
        # A grasp: thumb + finger opposition on the handle, or a hook (two or
        # more non-thumb finger groups on it); pulling a bar needs no thumb.
        self.opposition_raw = handle[:, :, 0] & handle[:, :, 1:6].any(axis=2)
        hook = handle[:, :, 1:5].sum(axis=2) >= ARTICULATION_CONFIG["hook_fingers"]
        self.grip_raw = self.opposition_raw | hook
        self.grip = np.column_stack([d(self.grip_raw[:, s]) for s in range(2)])
        self.q = np.asarray(arrays[f"scene/joint/{joint}_pos"], dtype=float)
        self.qd = np.asarray(arrays[f"scene/joint/{joint}_vel"], dtype=float)
        self.low, self.high = (float(v) for v in art["range"])
        self.opens = art["goal"] == "open"
        self.progress_speed = self.qd if self.opens else -self.qd
        self.actuate_speed = ARTICULATION_CONFIG["actuate_speed"]
        self.moving_raw = self.progress_speed > self.actuate_speed
        self.moving = d(self.moving_raw)
        self.open_threshold = self.low + art.get("open_fraction", .7) * (self.high - self.low)
        self.closed_tolerance = float(art.get("closed_tolerance", .01))
        # Reach is judged from the hand (a point along the fingers) to the
        # handle: a hook pose puts the wrist behind its home, so the wrist
        # itself moves away from the drawer while the fingers approach it.
        offset = art.get("handle_offset") or workspace_scene.handle_offset(prop)
        self.cup = np.asarray(arrays[f"scene/{prop}_pose"], dtype=float)[:, :3] + offset
        wrist = np.asarray(arrays["robot/wrist_pos"], dtype=float)
        quat = np.asarray(arrays["robot/wrist_quat"], dtype=float)
        w, x, y, z = (quat[..., k] for k in range(4))
        # Third column of the wrist rotation (site +z points along the fingers).
        along = np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], axis=-1)
        self.wrist = wrist + ARTICULATION_CONFIG["hand_reach"] * along
        self.fresh = np.asarray(arrays["input/fresh"], dtype=bool)
        self.live = metadata.get("source") == "live"

    window = Signals.window
    fresh_fraction = Signals.fresh_fraction


def articulated_phases(sig, active):
    """Phase codes for an open/close task: idle, reach, grasp, actuate, release, retreat.

    Actuate = the joint moving toward the goal while the active hand touches
    the prop. Pushing needs no grasp, so reach (or idle) can go straight to
    actuate. After a release, touching and moving it again re-enters actuate.
    """
    cfg, n, t, a = sig.cfg, sig.n, sig.t, active
    phase = np.zeros(n, dtype=np.int8)
    transitions = []
    toward = np.zeros(n)
    if n > 1:
        velocity = np.gradient(sig.wrist[:, a], t, axis=0)
        offset = sig.cup - sig.wrist[:, a]
        direction = offset / np.maximum(np.linalg.norm(offset, axis=1, keepdims=True), 1e-9)
        toward = np.sum(velocity * direction, axis=1)
    sig.toward = toward
    reaching = debounce(toward > cfg.reach_speed, t, cfg.debounce)
    touch, grip, moving = sig.touch[:, a], sig.grip[:, a], sig.moving
    grip_onsets = set(rising(grip).tolist())
    state, release_index, release_distance = IDLE, None, None

    def go(i, new, cause):
        nonlocal state
        if new != state:
            transitions.append((i, new, cause))
            state = new

    for i in range(n):
        distance = np.linalg.norm(sig.cup[i] - sig.wrist[i, a])
        pushing = touch[i] and moving[i]
        if state in (IDLE, REACH):
            if pushing:
                go(i, ACTUATE, "actuate")
            elif grip[i]:
                go(i, GRASP, "grip")
            elif state == IDLE and touch[i]:
                go(i, REACH, "touch")
            elif state == IDLE and reaching[i]:
                go(i, REACH, "reach_speed")
        elif state == GRASP:
            if pushing:
                go(i, ACTUATE, "actuate")
            elif not touch[i]:
                go(i, REACH, "touch")
        elif state == ACTUATE:
            if not touch[i]:
                go(i, RELEASE, "touch")
        elif state in (RELEASE, RETREAT):
            if pushing:
                go(i, ACTUATE, "actuate")
            elif i in grip_onsets:
                go(i, GRASP, "grip")
            elif state == RELEASE and distance - release_distance > cfg.retreat_distance:
                go(i, RETREAT, "retreat_distance")
            elif state == RELEASE and t[i] - t[release_index] >= cfg.retreat_time:
                go(i, RETREAT, "retreat_time")
        if transitions and transitions[-1][0] == i and state == RELEASE:
            release_index, release_distance = i, distance
        phase[i] = state
    return phase, transitions


def articulated_events(sig, transitions, active):
    events = []

    def add(index, kind, side=None, **extra):
        events.append({"t": float(sig.t[index]), "sample": int(index), "kind": kind,
                       "side": side, **extra})

    any_touch = sig.touch.any(axis=1)
    if any_touch.any():
        index = int(np.argmax(any_touch))
        add(index, "first_touch", SIDES[active if sig.touch[index, active] else 1 - active])
    # Threshold crossings during the episode (not a state it starts in).
    for kind, inside in ((f"{sig.object}_open", sig.q >= sig.open_threshold),
                         (f"{sig.object}_closed", sig.q <= sig.closed_tolerance)):
        for i in rising(inside):
            if i > 0:
                add(i, kind)
    previous = IDLE
    grasps = 0
    for i, new, _ in transitions:
        if new == ACTUATE:
            add(i, "actuate_start", SIDES[active])
        elif new == RELEASE:
            add(i, "release", SIDES[active])
        if (new == GRASP and grasps) or (new == ACTUATE and previous in (RELEASE, RETREAT)):
            add(i, "regrasp", SIDES[active])
        grasps += new == GRASP
        previous = new
    events.sort(key=lambda event: (event["sample"], event["kind"]))
    return events


def articulated_outcome(sig, active, events):
    """open_drawer: opened, released, settled; close_drawer: closed, released, settled."""
    cfg = sig.cfg
    duration = float(sig.t[-1] - sig.t[0]) if sig.n else 0.
    window = np.flatnonzero(sig.t >= sig.t[-1] - cfg.settle_window - 1e-9)
    q, speed = sig.q[window], np.abs(sig.qd[window])
    settle_speed = ARTICULATION_CONFIG["joint_settle_speed"]
    if sig.opens:
        goal_key, goal_ok = "opened", bool(len(window) and q.min() >= sig.open_threshold)
        goal_margin = travel_margin(q.min(), sig.open_threshold, sig.low, sig.high) if len(window) else 0.
    else:
        goal_key, goal_ok = "closed", bool(len(window) and q.max() <= sig.closed_tolerance)
        goal_margin = travel_margin(q.max(), sig.closed_tolerance, sig.low, sig.high) if len(window) else 0.
    criteria = {goal_key: goal_ok,
                "released": bool(len(window) and not sig.touch[window].any()),
                "settled": bool(len(window) and speed.max() < settle_speed)}
    margins = {goal_key: goal_margin, "released": 1.,
               "settled": float(ratio_margin(speed.max(), settle_speed)) if len(window) else 0.}
    long_enough = duration >= max(cfg.min_duration, cfg.settle_window)
    success = all(criteria.values()) and long_enough
    reason = None
    if not success:
        failing = {"never_touched": not sig.touch.any(), "not_opened": not criteria.get("opened", True),
                   "not_closed": not criteria.get("closed", True), "not_released": not criteria["released"],
                   "not_settled": not criteria["settled"], "too_short": not long_enough}
        reason = next(name for name in ARTICULATED_FAILURE_ORDER if failing[name])
    fresh = sig.fresh_fraction(window, active)
    both = sig.grip.all(axis=1)
    return {
        "outcome": "success" if success else "failure", "success": success, "failure_reason": reason,
        "criteria": criteria, "margins": margins,
        "confidence": float(np.clip(min(margins.values()) * fresh, 0, 1)),
        "settle_fresh_frac": float(fresh), "duration_s": duration,
        "active_side": SIDES[active], "bimanual": bool(both.any()),
        "regrasp_count": sum(1 for event in events if event["kind"] == "regrasp"),
        "placement": None, "final_joint": float(sig.q[-1]) if sig.n else None,
    }


def label_articulated(arrays, metadata, cfg=LabelConfig()):
    """Phase labels, events and outcome for an articulated task (open/close drawer)."""
    sig = ArticulatedSignals(arrays, metadata, cfg)
    if sig.n < 2:
        raise ValueError("Episode needs at least two samples to label")
    contact_time = sig.touch.sum(axis=0)
    active = 0 if contact_time[0] > contact_time[1] else 1  # ties -> right
    phase, transitions = articulated_phases(sig, active)
    segments = build_segments(sig, phase, transitions, active)
    events = articulated_events(sig, transitions, active)
    return {
        "labeler_version": LABELER_VERSION, "config": {**asdict(cfg), **ARTICULATION_CONFIG},
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "phase": phase, "phase_names": list(PHASES), "segments": segments,
        "events": events, "outcome": articulated_outcome(sig, active, events),
    }


def summary_line(episode_id, labels):
    outcome = labels["outcome"]
    if outcome.get("success") is None:
        result = "NOT EVALUATED"
    else:
        result = "SUCCESS" if outcome["success"] else f"FAIL ({outcome['failure_reason']})"
        result += f" conf {outcome['confidence']:.2f}"
    phases = []
    for segment in labels["segments"]:
        if not phases or phases[-1] != segment["phase"]:
            phases.append(segment["phase"])
    return (f"{episode_id}: {result} · {outcome['active_side']} hand · "
            f"regrasps {outcome['regrasp_count']} · " + " > ".join(phases))
