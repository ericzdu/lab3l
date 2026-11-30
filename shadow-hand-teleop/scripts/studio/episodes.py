"""Read-only episode access for lab3l Studio (demo cut): list, detail, video path.

Every folder name from a request goes through `resolve()`, which only returns
real episode folders directly inside the episodes directory (not `_junk`, no
`..`, no absolute paths, no symlinks pointing elsewhere).
"""
from __future__ import annotations

import json
from pathlib import Path
import re

CAMERAS = ("overview", "operator")
FOLDER_PATTERN = re.compile(r"^\d{8}-\d{6}_[A-Za-z0-9_-]+_(\d{4,})$")
# Projector wording for each labeler failure_reason (episode_labels.FAILURE_ORDER,
# ARTICULATED_FAILURE_ORDER and COMPOUND_FAILURE_ORDER), and "not_reached" for a
# step of an ordered task that never started.
FRIENDLY_REASONS = {
    "never_touched": "never touched the cup",
    "never_lifted": "never lifted",
    "dropped_outside_tray": "dropped outside tray",
    "tipped_over": "cup tipped over",
    "not_in_tray": "not in the tray",
    "not_released": "never let go",
    "not_settled": "cup still moving",
    "too_short": "too short",
    "not_opened": "drawer not open far enough",
    "not_closed": "drawer not fully closed",
    "drawer_not_opened": "drawer never opened far enough",
    "block_not_in_drawer": "block not put in the drawer",
    "drawer_not_closed": "drawer not fully closed",
    "block_fell_out": "block fell out of the drawer",
    "not_reached": "not reached",
}
# Open/close tasks (open_drawer): the same reasons about the drawer, not a cup.
ARTICULATED_REASONS = {"never_touched": "never touched the drawer", "not_settled": "drawer still moving"}
# Ordered compound tasks (block_in_drawer): the drawer and the block.
COMPOUND_REASONS = {"never_touched": "never touched the drawer or block",
                    "not_settled": "drawer or block still moving"}
PLACEMENT = {"placed": "placed", "dropped_in": "dropped in"}
# Phases whose duration the one-line strip shows; the rest are named only.
TIMED_PHASES = ("reach", "grasp", "transport", "place", "actuate")


def friendly_reason(reason, articulated=False, compound=False):
    if reason is None:
        return None
    if compound and reason in COMPOUND_REASONS:
        return COMPOUND_REASONS[reason]
    if articulated and reason in ARTICULATED_REASONS:
        return ARTICULATED_REASONS[reason]
    return FRIENDLY_REASONS.get(reason, str(reason).replace("_", " "))


def resolve(root, folder):
    """Episode folder Path for a request's folder name, or None if not allowed."""
    if not isinstance(folder, str) or not FOLDER_PATTERN.match(folder):
        return None
    root = Path(root).resolve()
    path = root / folder
    try:
        real = path.resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    if real.parent != root or not real.is_dir() or not (real / "episode.json").is_file():
        return None
    return real


def read_metadata(path):
    return json.loads((Path(path) / "episode.json").read_text())


def outcome_of(metadata):
    return ((metadata.get("labels") or {}).get("outcome")) or {}


def is_compound(outcome):
    """An ordered task with steps (block_in_drawer): its outcome lists their stretches."""
    return "stretches" in outcome


def summary(path, metadata):
    outcome = outcome_of(metadata)
    match = FOLDER_PATTERN.match(path.name)
    success = outcome.get("success")
    return {
        "folder": path.name,
        "number": int(match.group(1)),
        "created_utc": metadata.get("created_utc"),
        "duration_s": round(float(metadata.get("duration_sim_s") or 0), 1),
        "outcome": "success" if success is True else "fail" if success is False else "unlabeled",
        "failure_reason": outcome.get("failure_reason"),
        "friendly_reason": friendly_reason(outcome.get("failure_reason"),
                                           bool((metadata.get("scene") or {}).get("articulation")),
                                           is_compound(outcome)),
        "confidence": outcome.get("confidence"),
        "placement": PLACEMENT.get(outcome.get("placement")),
        "grasp_assist": bool(metadata.get("grasp_assist")),
        "source": metadata.get("source"),
    }


def list_episodes(root):
    """Kept episodes (not `_junk`), newest first, plus header counts."""
    root = Path(root)
    rows = []
    if root.is_dir():
        for path in root.iterdir():
            real = resolve(root, path.name)
            if real is None:
                continue
            try:
                rows.append(summary(real, read_metadata(real)))
            except (OSError, ValueError):
                continue
    rows.sort(key=lambda row: (row["created_utc"] or "", row["number"]), reverse=True)
    return {"episodes": rows, "count": len(rows),
            "successes": sum(row["outcome"] == "success" for row in rows)}


def phase_strip(segments):
    """'reach 1.1 s · grasp 1.1 s · lift · transport 3.8 s · ...' (idle/recover left out)."""
    parts, previous = [], None
    durations = {}
    order = []
    for segment in segments or []:
        phase = segment.get("phase")
        if phase in (None, "idle"):
            continue
        if phase != previous:
            order.append(phase)
            durations[len(order) - 1] = 0.
        durations[len(order) - 1] += float(segment["end_t"]) - float(segment["start_t"])
        previous = phase
    for index, phase in enumerate(order):
        parts.append(f"{phase} {durations[index]:.1f} s" if phase in TIMED_PHASES else phase)
    return " · ".join(parts)


def steps_of(labels):
    """Per-step stretches and results for a task with steps, in the order done ([] otherwise).

    Each entry: step, start_t / end_t (None for a step never reached),
    outcome ("success" / "fail" / "not reached") and friendly_reason. Times come
    from outcome.stretches (ordered tasks) or the segments' "step" (set_the_table).
    """
    from workspace_scene import task_articulation
    outcome = labels.get("outcome") or {}
    results = outcome.get("steps") or {}
    if not results:
        return []
    spans = {}
    for stretch in outcome.get("stretches") or []:
        spans[stretch["step"]] = (stretch["start_t"], stretch["end_t"])
    if not spans:
        for segment in labels.get("segments") or []:
            step = segment.get("step")
            if step is not None:
                start, end = spans.get(step, (segment["start_t"], segment["end_t"]))
                spans[step] = (min(start, segment["start_t"]), max(end, segment["end_t"]))
    order = list(outcome.get("order") or []) + [step for step in results if step not in (outcome.get("order") or [])]
    rows = []
    for step in order:
        result = results.get(step) or {}
        start, end = spans.get(step, (None, None))
        success = result.get("success")
        state = "not reached" if result.get("outcome") == "not_reached" else \
            "success" if success else "fail" if success is False else "unlabeled"
        reason = result.get("failure_reason") if state == "fail" else None
        rows.append({"step": step, "start_t": start, "end_t": end, "outcome": state,
                     "friendly_reason": friendly_reason(reason, task_articulation(step) is not None)})
    rows.sort(key=lambda row: (row["start_t"] is None, row["start_t"] or 0))
    return rows


def detail(path):
    """Everything the result card needs: outcome, segments, events and video timing."""
    import h5py
    metadata = read_metadata(path)
    labels = metadata.get("labels") or {}
    video = metadata.get("video") or {}
    cameras = {}
    with h5py.File(Path(path) / "episode.h5", "r") as file:
        duration = float(file["time/sim"][-1]) if len(file["time/sim"]) else 0.
        for camera in CAMERAS:
            name = f"video/{camera}/frame_time"
            if (Path(path) / f"cam_{camera}.mp4").is_file() and name in file:
                cameras[camera] = {"frame_time": [round(float(t), 4) for t in file[name][...]]}
    return {
        **summary(path, metadata),
        "duration_s": round(duration, 3),
        "labeler_version": labels.get("labeler_version"),
        "segments": [{key: segment.get(key) for key in ("phase", "side", "start_t", "end_t", "confidence")}
                     for segment in labels.get("segments") or []],
        "events": [{key: event.get(key) for key in ("t", "kind", "side")}
                   for event in labels.get("events") or []],
        "phase_strip": phase_strip(labels.get("segments")),
        "steps": steps_of(labels),
        "video_fps": video.get("fps"),
        "cameras": cameras,
    }


def video_path(root, folder, camera):
    path = resolve(root, folder)
    if path is None or camera not in CAMERAS:
        return None
    mp4 = path / f"cam_{camera}.mp4"
    return mp4 if mp4.is_file() and not mp4.is_symlink() else None
