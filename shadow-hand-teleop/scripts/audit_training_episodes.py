"""Audit recorded HDF5 episodes and build a deterministic candidate manifest.

This audits state observations (qpos + qvel) and recorded ctrl actions. It does
not train a policy or claim that the state/action timing is suitable for one.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
REQUIRED = ("time/sim", "robot/qpos", "robot/qvel", "robot/ctrl")
SAMPLE_GROUPS = ("time", "robot", "input", "scene", "contacts", "assist")
FIELDS = ("episode_id", "path", "sha256", "task", "success", "source",
          "samples", "qpos_dim", "qvel_dim", "observation_dim", "action_dim",
          "selected", "issues")


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def finite(dataset):
    """Check numeric values in bounded chunks without loading a whole episode."""
    for start in range(0, dataset.shape[0], 4096):
        if not np.isfinite(dataset[start:start + 4096]).all():
            return False
    return True


def inspect(path, root):
    row = dict.fromkeys(FIELDS, "")
    row.update(episode_id=path.parent.name, path=path.relative_to(root).as_posix(),
               sha256=digest(path), selected=False)
    issues = []
    try:
        with h5py.File(path, "r") as file:
            if file.attrs.get("schema") != "lab3l.episode" or file.attrs.get("schema_version") != 2:
                issues.append("unexpected schema/version")
            try:
                metadata = json.loads(file.attrs["metadata"])
            except (KeyError, TypeError, ValueError):
                metadata = {}
                issues.append("missing/invalid metadata")
            row.update(task=metadata.get("task", ""), source=metadata.get("source", ""))
            if metadata.get("episode_id") != row["episode_id"]:
                issues.append("episode ID mismatch")
            success = ((metadata.get("labels") or {}).get("outcome") or {}).get("success")
            row["success"] = str(success).lower() if isinstance(success, bool) else "unlabeled"
            if not isinstance(success, bool):
                issues.append("missing success label")
            for key in REQUIRED:
                if key not in file or not isinstance(file[key], h5py.Dataset):
                    issues.append("missing " + key)
            if all(key in file and isinstance(file[key], h5py.Dataset) for key in REQUIRED):
                n = file["time/sim"].shape[0] if file["time/sim"].ndim else 0
                row["samples"] = n
                if file["time/sim"].ndim != 1:
                    issues.append("invalid shape time/sim")
                if not n:
                    issues.append("empty episode")
                if metadata.get("samples") != n:
                    issues.append("metadata sample count mismatch")
                for key in ("robot/qpos", "robot/qvel", "robot/ctrl"):
                    data = file[key]
                    if data.ndim != 2 or data.shape[1] == 0:
                        issues.append("invalid shape " + key)
                    else:
                        row[{"robot/qpos": "qpos_dim", "robot/qvel": "qvel_dim",
                             "robot/ctrl": "action_dim"}[key]] = data.shape[1]
                if row["qpos_dim"] != "" and row["qvel_dim"] != "":
                    row["observation_dim"] = row["qpos_dim"] + row["qvel_dim"]
                def check_stream(name, obj):
                    if isinstance(obj, h5py.Dataset) and name.split("/", 1)[0] in SAMPLE_GROUPS:
                        if not obj.shape or obj.shape[0] != n:
                            issues.append("length mismatch " + name)
                file.visititems(check_stream)
                for key in REQUIRED:
                    data = file[key]
                    if not data.shape or data.dtype.kind not in "biuf" or not finite(data):
                        issues.append("missing/nonfinite values " + key)
                if file["time/sim"].ndim == 1 and n > 1:
                    times = file["time/sim"][:]
                    if not np.all(np.diff(times) > 0):
                        issues.append("non-increasing simulation time")
    except (OSError, ValueError) as exc:
        issues.append("unreadable HDF5: " + type(exc).__name__)
    row["issues"] = "; ".join(sorted(set(issues)))
    return row


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", nargs="?", type=Path, default=PROJECT / "data/episodes",
                        help="directory containing <episode_id>/episode.h5")
    parser.add_argument("--task", default="cup_to_tray")
    parser.add_argument("--include-failures", action="store_true",
                        help="include explicitly failed, valid episodes (never unlabeled)")
    parser.add_argument("--output-dir", type=Path, default=Path("audit_output"))
    args = parser.parse_args()
    root = args.episodes.resolve()
    paths = sorted(root.glob("*/episode.h5")) if root.is_dir() else []
    rows = [inspect(path, root) for path in paths]
    expected = None
    for row in rows:
        if row["task"] != args.task or row["issues"]:
            continue
        shape = (row["qpos_dim"], row["qvel_dim"], row["action_dim"])
        if expected is None:
            expected = shape
        elif shape != expected:
            row["issues"] = "dimensions differ from first valid task episode: " + str(expected)
            continue
        row["selected"] = row["success"] == "true" or (args.include_failures and row["success"] == "false")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "audit.csv", rows)
    selected = [row for row in rows if row["selected"]]
    write_csv(args.output_dir / "manifest.csv", selected)
    for row in rows:
        print("{episode_id}: task={task} success={success} N={samples} obs={observation_dim} "
              "action={action_dim} selected={selected} issues={issues}".format(**row))
    print("found={} selected={} audit={} manifest={}".format(
        len(rows), len(selected), args.output_dir / "audit.csv", args.output_dir / "manifest.csv"))
    if not paths:
        parser.exit(2, "No episode.h5 files found under {}\n".format(root))


if __name__ == "__main__":
    main()
