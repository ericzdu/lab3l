"""Seeded layout and physics randomization for scenarios (randomize.py, HOL-51)."""
import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import randomize
import scenarios
import workspace_scene as ws
from test_scenarios import GOOD, ScenarioFolder

RANDOM = copy.deepcopy(GOOD)
RANDOM["name"] = "test_random"
RANDOM["randomize"] = {"objects": {"apple": {"position_m": .03, "yaw_degrees": 180},
                                   "plate": {"position_m": .02}},
                       "mass_scale": [.8, 1.2], "friction_scale": [.5, 1.5]}
APPLE, PLATE = "test_random_apple", "real_plate"


class RandomizeTests(ScenarioFolder):
    def setUp(self):
        super().setUp()
        self.write(RANDOM)
        scenarios.register(self.folder, quiet=True)

    def test_block_is_registered_by_prop_name(self):
        spec = randomize.spec("test_random")
        self.assertEqual(set(spec["objects"]), {APPLE, PLATE})
        self.assertEqual(spec["objects"][PLATE], {"position_m": .02, "yaw_degrees": 0.})
        self.assertEqual(spec["friction_scale"], (.5, 1.5))
        self.assertIsNone(randomize.spec("apple_to_plate"))   # built-in tasks: none

    def test_bad_blocks_name_the_field(self):
        cases = {
            "randomize may only hold": {"objects": {"apple": {"position_m": .01}}, "colour": 1},
            "randomize.objects must map": {"objects": {}},
            'randomize.objects.pear: "pear"': {"objects": {"pear": {"position_m": .01}}},
            "randomize.objects.apple may hold": {"objects": {"apple": {"size": 2}}},
            "position_m must be 0-": {"objects": {"apple": {"position_m": .5}}},
            "yaw_degrees must be 0-180": {"objects": {"apple": {"yaw_degrees": 270}}},
            "mass_scale must be [low, high]": {"objects": {"apple": {"position_m": .01}},
                                              "mass_scale": [1]},
            "needs 0 < low <= high": {"objects": {"apple": {"position_m": .01}},
                                      "friction_scale": [1.2, .8]},
        }
        for expected, block in cases.items():
            with self.subTest(expected=expected):
                config = copy.deepcopy(GOOD)
                config["randomize"] = block
                self.assertIn(expected, self.load_error(config))

    def test_same_seed_same_sample_and_seeds_differ(self):
        first = randomize.sample("test_random", 3, check_reach=False)
        again = randomize.sample("test_random", 3, check_reach=False)
        other = randomize.sample("test_random", 4, check_reach=False)
        self.assertEqual(first, again)
        self.assertNotEqual(first["objects"], other["objects"])
        self.assertEqual((first["seed"], first["task"]), (3, "test_random"))
        json.dumps(first)   # stored in episode.json as is

    def test_samples_stay_in_range_and_valid(self):
        apple_xy = np.array(ws.PROPS[APPLE]["xy"])
        plate_xy = np.array(ws.PROPS[PLATE]["xy"])
        for seed in range(20):
            sample = randomize.sample("test_random", seed, check_reach=False)
            apple, plate = sample["objects"][APPLE], sample["objects"][PLATE]
            self.assertLessEqual(np.abs(np.subtract(apple["xy"], apple_xy)).max(), .03 + 1e-9)
            self.assertLessEqual(np.abs(np.subtract(plate["xy"], plate_xy)).max(), .02 + 1e-9)
            self.assertEqual(plate["yaw_degrees"], 0.)
            for values in (apple, plate):
                self.assertTrue(.8 <= values["mass_scale"] <= 1.2)
                self.assertTrue(.5 <= values["friction_scale"] <= 1.5)
            with randomize.applied(sample):
                self.assertFalse(scenarios.off_worktop(APPLE))
                self.assertEqual(scenarios.overlaps(ws.task_props("test_random")), [])

    def test_applied_restores_props(self):
        before = copy.deepcopy({n: ws.PROPS[n] for n in (APPLE, PLATE)})
        sample = randomize.sample("test_random", 1, check_reach=False)
        with randomize.applied(sample):
            self.assertEqual(ws.PROPS[APPLE]["xy"], tuple(sample["objects"][APPLE]["xy"]))
            self.assertEqual(ws.PROPS[PLATE]["yaw"], 0.)
            np.testing.assert_allclose(ws.prop_start(APPLE)[:2], sample["objects"][APPLE]["xy"])
        self.assertEqual({n: ws.PROPS[n] for n in (APPLE, PLATE)}, before)   # no "yaw" left on the plate

    def test_gives_up_with_a_clear_error(self):
        with mock.patch.object(randomize, "_layout_problem", return_value="apple off the worktop"):
            with self.assertRaises(ValueError) as caught:
                randomize.sample("test_random", 0, max_attempts=5)
        self.assertIn("5 tries", str(caught.exception))
        self.assertIn("apple off the worktop", str(caught.exception))
        for bad in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                randomize.sample("test_random", bad)
        with self.assertRaises(ValueError):
            randomize.sample("apple_to_plate", 0)

    def test_apply_physics_scales_mass_inertia_and_sliding_friction(self):
        from view_dual_arms import setup
        sample = randomize.sample("test_random", 2, check_reach=False)
        with randomize.applied(sample), contextlib.redirect_stdout(io.StringIO()):
            model, _, _, _ = setup("human", workspace=True, props=ws.task_props("test_random"))
        body = model.body(APPLE).id
        geoms = np.flatnonzero(model.geom_bodyid == body)
        mass, inertia = model.body_mass[body], model.body_inertia[body].copy()
        friction = model.geom_friction[geoms].copy()
        randomize.apply_physics(model, sample)
        values = sample["objects"][APPLE]
        self.assertAlmostEqual(model.body_mass[body], mass * values["mass_scale"])
        np.testing.assert_allclose(model.body_inertia[body], inertia * values["mass_scale"])
        np.testing.assert_allclose(model.geom_friction[geoms, 0], friction[:, 0] * values["friction_scale"])
        np.testing.assert_allclose(model.geom_friction[geoms, 1:], friction[:, 1:])   # spin/roll unchanged


class RandomizedEpisodeTests(unittest.TestCase):
    """End to end on the committed fruit_to_plate: reach-checked layout, recorded and stored."""
    def test_seeded_scripted_episode_records_its_sample(self):
        import h5py
        from scripted_prop_tasks import run
        scenarios.register(quiet=True)
        before = copy.deepcopy(ws.PROPS["fruit_to_plate_apple"])
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            directory, labels, _ = run("fruit_to_plate", folder, seed=1)
            metadata = json.loads((Path(directory) / "episode.json").read_text())
            sample = metadata["randomization"]
            self.assertEqual(sample, randomize.sample("fruit_to_plate", 1))   # rebuildable from the seed
            self.assertTrue(sample["reach_checked"])
            with h5py.File(Path(directory) / "episode.h5") as file:
                for name, values in sample["objects"].items():
                    start = file[f"scene/{name}_pose"][0, :2]
                    np.testing.assert_allclose(start, values["xy"], atol=1e-4)
        self.assertIsNotNone(labels)
        self.assertEqual(ws.PROPS["fruit_to_plate_apple"], before)   # put back after the run


if __name__ == "__main__":
    unittest.main()
