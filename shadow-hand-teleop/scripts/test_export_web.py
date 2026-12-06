"""The browser demo's exports (export_web_scene.py, export_web_episodes.py)."""
import gzip
import json
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

import export_web_episodes
import export_web_scene
from human_arms import build_human_model
from workspace_scene import task_props


class SceneExportTests(unittest.TestCase):
    def test_export_compiles_back_to_the_desktop_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = export_web_scene.export("cup_to_tray", tmp)   # raises if the round trip differs
            meta = json.loads((out / "meta.json").read_text())
            desktop = build_human_model(workspace=True, props=task_props("cup_to_tray"))
            # Same qpos layout as recorded episodes: replay depends on it.
            self.assertEqual(meta["nq"], desktop.nq)
            self.assertEqual(len(meta["home_qpos"]), desktop.nq)
            self.assertEqual(meta["joint_names"], [desktop.joint(i).name for i in range(desktop.njnt)])
            for name in meta["assets"]:
                self.assertTrue((Path(tmp) / "assets" / f"{name}.gz").exists(), name)
            self.assertIn('name="left_web_drive"', (out / "scene.xml").read_text())


class EpisodeExportTests(unittest.TestCase):
    def test_resample_keeps_recorded_rows(self):
        time = np.array([0, .01, .02, .05, .1])
        qpos = np.arange(5)[:, None] * np.ones((5, 3))
        frames = export_web_episodes.resample(time, qpos, fps=20)
        np.testing.assert_array_equal(frames[:, 0], [0, 3, 4])

    def test_convert_writes_frames_and_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "sim" / "cup_to_tray").mkdir(parents=True)
            (tmp / "sim" / "cup_to_tray" / "meta.json").write_text(json.dumps({"nq": 4}))
            episode = tmp / "ep"
            episode.mkdir()
            with h5py.File(episode / "episode.h5", "w") as h5:
                h5["time/sim"] = np.linspace(1, 2, 101)
                h5["robot/qpos"] = np.random.default_rng(0).normal(size=(101, 4))
            segments = [{"phase": "reach", "start_t": 1.0, "end_t": 1.5, "side": "right"}]
            (episode / "episode.json").write_text(json.dumps({
                "episode_id": "ep1", "task": "cup_to_tray", "source": "keyboard", "grasp_assist": False,
                "labels": {"segments": segments, "outcome": {"outcome": "failure", "failure_reason": "never_lifted"}}}))
            entry = export_web_episodes.convert(episode, tmp / "sim", fps=10)
            self.assertEqual((entry["frames"], entry["nq"], entry["outcome"]), (11, 4, "failure"))
            self.assertEqual(entry["segments"][0]["start"], 0.0)   # times start at the episode
            data = gzip.decompress((tmp / "sim" / "episodes" / "ep1.bin.gz").read_bytes())
            self.assertEqual(len(data), 11 * 4 * 4)


if __name__ == "__main__":
    unittest.main()
