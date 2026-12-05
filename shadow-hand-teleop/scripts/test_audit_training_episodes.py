"""End-to-end audit checks with tiny synthetic, labeled episode files."""
import csv
import json
import sys

import h5py
import numpy as np

import audit_training_episodes


def make_episode(root, number, *, success=True, bad_action=False, short_qvel=False):
    episode_id = f"20261204-120000_cup_to_tray_{number:04d}"
    folder = root / episode_id
    folder.mkdir(parents=True)
    path = folder / "episode.h5"
    metadata = {"episode_id": episode_id, "task": "cup_to_tray", "source": "keyboard",
                "samples": 3, "labels": {"outcome": {"success": success}}}
    with h5py.File(path, "w") as file:
        file.attrs["schema"] = "lab3l.episode"
        file.attrs["schema_version"] = 2
        file.attrs["metadata"] = json.dumps(metadata)
        file.create_dataset("time/sim", data=[0.0, 0.1, 0.2])
        file.create_dataset("robot/qpos", data=np.ones((3, 4)))
        file.create_dataset("robot/qvel", data=np.ones((2 if short_qvel else 3, 4)))
        actions = np.ones((3, 2))
        if bad_action:
            actions[1, 0] = np.nan
        file.create_dataset("robot/ctrl", data=actions)
        # Missing raw tracking is normal for keyboard recordings.
        file.create_dataset("input/wrist", data=np.full((3, 2, 4, 4), np.nan))
        # Video frames use a separate clock and need not match sample count.
        file.create_dataset("video/front/frames", data=np.zeros((1, 2, 2, 3)))
    return episode_id


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_audit_filters_labels_and_rejects_bad_state_action(tmp_path, monkeypatch):
    episodes = tmp_path / "episodes"
    good = make_episode(episodes, 1)
    failed = make_episode(episodes, 2, success=False)
    unlabeled = make_episode(episodes, 3, success=None)
    bad = make_episode(episodes, 4, bad_action=True)
    short = make_episode(episodes, 5, short_qvel=True)

    out = tmp_path / "success_only"
    monkeypatch.setattr(sys, "argv", ["audit", str(episodes), "--output-dir", str(out)])
    audit_training_episodes.main()
    audit = {row["episode_id"]: row for row in read_csv(out / "audit.csv")}
    manifest = read_csv(out / "manifest.csv")
    assert [row["episode_id"] for row in manifest] == [good]
    assert manifest[0]["observation_dim"] == "8"
    assert manifest[0]["action_dim"] == "2"
    assert len(manifest[0]["sha256"]) == 64
    assert audit[failed]["success"] == "false" and audit[failed]["issues"] == ""
    assert "missing success label" in audit[unlabeled]["issues"]
    assert "missing/nonfinite values robot/ctrl" in audit[bad]["issues"]
    assert "length mismatch robot/qvel" in audit[short]["issues"]

    out = tmp_path / "with_failures"
    monkeypatch.setattr(sys, "argv", ["audit", str(episodes), "--include-failures",
                                   "--output-dir", str(out)])
    audit_training_episodes.main()
    assert [row["episode_id"] for row in read_csv(out / "manifest.csv")] == [good, failed]
