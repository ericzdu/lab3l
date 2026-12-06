"""Convert recorded episodes for replay on the site's browser demo.

For each episode folder (episode.h5 + episode.json) whose task has an exported
scene (export_web_scene.py), writes into site/public/sim/episodes/:

- <episode_id>.bin.gz: robot/qpos resampled to --fps, float32, row-major
  (frames x nq), gzipped. Replay is kinematic: the browser sets qpos per
  frame, so it shows exactly what was recorded.
- index.json: one entry per episode: task, source, outcome and failure
  reason, grasp assist, duration, frame count and the labeled phase segments.

Re-running replaces an episode's entry; entries for other episodes are kept.

    .venv/bin/python scripts/export_web_episodes.py data/episodes/<id> [...]
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import h5py
import numpy as np

SITE_SIM = Path(__file__).resolve().parents[2] / "site" / "public" / "sim"


def resample(time, qpos, fps):
    """Nearest earlier sample at each frame time (keeps quaternions valid)."""
    frames = np.arange(time[0], time[-1] + 1e-9, 1 / fps)
    index = np.clip(np.searchsorted(time, frames, side="right") - 1, 0, len(time) - 1)
    return qpos[index]


def convert(folder, out_root=SITE_SIM, fps=30):
    folder = Path(folder)
    info = json.loads((folder / "episode.json").read_text())
    task, episode_id = info["task"], info["episode_id"]
    scene = out_root / task / "meta.json"
    if not scene.exists():
        raise SystemExit(f"{episode_id}: no exported scene for {task}; run export_web_scene.py --task {task}")
    nq = json.loads(scene.read_text())["nq"]
    with h5py.File(folder / "episode.h5") as h5:
        time = np.asarray(h5["time/sim"], float)
        qpos = np.asarray(h5["robot/qpos"], float)
    if qpos.shape[1] != nq:
        raise SystemExit(f"{episode_id}: qpos has {qpos.shape[1]} values, the {task} scene has {nq}")
    frames = resample(time - time[0], qpos, fps).astype(np.float32)
    out = out_root / "episodes"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{episode_id}.bin.gz").write_bytes(gzip.compress(frames.tobytes(), 9, mtime=0))
    labels = info.get("labels") or {}
    outcome = labels.get("outcome") or {}
    segments = [{"phase": s["phase"], "start": round(s["start_t"] - time[0], 3),
                 "end": round(s["end_t"] - time[0], 3), "side": s.get("side"), "object": s.get("object")}
                for s in labels.get("segments", [])]
    return {
        "id": episode_id, "task": task, "source": info.get("source"),
        "outcome": outcome.get("outcome", "not_evaluated"),
        "failure_reason": outcome.get("failure_reason"),
        "grasp_assist": bool(info.get("grasp_assist")),
        "duration": round(float(time[-1] - time[0]), 3),
        "fps": fps, "frames": int(len(frames)), "nq": nq,
        "segments": segments,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("episodes", nargs="+", help="Episode folders")
    parser.add_argument("--out", default=str(SITE_SIM), help="Output root (default: site/public/sim)")
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()
    out_root = Path(args.out)
    index_path = out_root / "episodes" / "index.json"
    index = json.loads(index_path.read_text())["episodes"] if index_path.exists() else []
    for folder in args.episodes:
        entry = convert(folder, out_root, args.fps)
        index = [e for e in index if e["id"] != entry["id"]] + [entry]
        print(f"{entry['id']}: {entry['frames']} frames, {entry['outcome']}", flush=True)
    index.sort(key=lambda e: (e["task"], e["id"]))
    index_path.write_text(json.dumps({"episodes": index}, indent=1) + "\n")


if __name__ == "__main__":
    main()
