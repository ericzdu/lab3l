"""HOL-50 drawer: model, placement, reach, tasks, recorder and labels (headless)."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import workspace_scene as ws
from check_reach import MIN_CLEARANCE, drawer_clearance, drawer_path
from view_dual_arms import advance_physics, setup


def build(props=("drawer",), task=None):
    with contextlib.redirect_stdout(io.StringIO()):
        return setup("human", workspace=True, props=list(props), task=task)


class DrawerModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.data, cls.controller, cls.hands = build()
        joint = cls.model.joint("drawer_slide")
        cls.q, cls.v = int(joint.qposadr[0]), int(joint.dofadr[0])

    def setUp(self):
        self.controller.reset(self.data)

    def run_for(self, seconds):
        for _ in range(int(seconds / (5 * self.model.opt.timestep))):
            self.controller.command(self.data)
            advance_physics(self.model, self.data, self.controller)

    def test_builds_with_one_slide_joint_and_no_extra_actuators(self):
        base = build(())[0]
        self.assertEqual((self.model.nq, self.model.nv, self.model.nu), (base.nq + 1, base.nv + 1, base.nu))
        joint = self.model.joint("drawer_slide")
        np.testing.assert_allclose(joint.range, [0, .12])
        self.assertTrue(joint.limited[0] if hasattr(joint.limited, "__len__") else joint.limited)
        # Cabinet is fixed: no free joint anywhere for the drawer prop.
        self.assertNotIn("drawer_free", [self.model.joint(i).name for i in range(self.model.njnt)])
        for name in ("drawer_handle", "drawer_front", "drawer_cabinet_floor", "drawer_cabinet_back"):
            self.model.geom(name)
        self.assertEqual(self.model.body("drawer_cabinet").jntnum[0], 0)

    def test_handle_where_the_scene_says(self):
        np.testing.assert_allclose(self.data.geom("drawer_handle").xpos, ws.handle_center("drawer"), atol=1e-9)
        self.data.qpos[self.q] = .07
        import mujoco
        mujoco.mj_forward(self.model, self.data)
        np.testing.assert_allclose(self.data.geom("drawer_handle").xpos, ws.handle_center("drawer", .07),
                                   atol=1e-9)

    def test_stays_put_under_gravity(self):
        for start in (0., .06, .12):
            self.controller.reset(self.data)
            self.data.qpos[self.q] = start
            self.run_for(2.)
            self.assertAlmostEqual(self.data.qpos[self.q], start, delta=.001, msg=start)

    def test_limits_and_damping(self):
        for start, speed, limit in ((.10, .6, .12), (.02, -.6, 0.)):
            self.controller.reset(self.data)
            self.data.qpos[self.q], self.data.qvel[self.v] = start, speed
            self.run_for(1.)
            self.assertAlmostEqual(self.data.qpos[self.q], limit, delta=.004)
        # Let go mid-way at 0.3 m/s: damping and friction stop it within a few cm.
        self.controller.reset(self.data)
        self.data.qpos[self.q], self.data.qvel[self.v] = .04, .3
        self.run_for(1.)
        self.assertLess(self.data.qpos[self.q] - .04, .04)
        self.assertLess(abs(self.data.qvel[self.v]), 1e-3)

    def test_reachable_with_margin_for_the_left_hand(self):
        self.assertGreaterEqual(drawer_clearance(self.controller, "left"), MIN_CLEARANCE)
        path = drawer_path("left")
        self.assertAlmostEqual(path[0][0] - path[-1][0], .12)   # the whole pull, toward the operator


class DrawerLayoutTests(unittest.TestCase):
    def test_on_the_worktop_clear_of_cup_and_tray(self):
        import scenarios
        self.assertFalse(scenarios.off_worktop("drawer"))
        self.assertEqual(scenarios.overlaps(["drawer"]), [])
        self.assertEqual(ws.prop_footprint("drawer"), ("box", (.10, .12)))

    def test_clashing_props_are_refused(self):
        with self.assertRaisesRegex(ValueError, "drawer and big_block|big_block and drawer"):
            ws.expand_props(["drawer", "big_block"])
        self.assertEqual(ws.expand_props(["drawer", "block"]), ["drawer", "block"])

    def test_existing_tasks_and_groups_do_not_load_the_drawer(self):
        self.assertNotIn("drawer", ws.PROP_GROUPS["all"])
        for task in ws.TASKS:
            if ws.task_scene_articulation(task) is None:
                self.assertNotIn("drawer", ws.task_props(task), task)



class DrawerTaskTests(unittest.TestCase):
    def test_task_helpers(self):
        for task in ("open_drawer", "close_drawer"):
            self.assertEqual(ws.task_objects(task), ["drawer"])
            self.assertEqual(ws.task_props(task), ["drawer"])
            self.assertEqual(ws.task_held_objects(task), ["drawer"])
            self.assertEqual(ws.TASKS[task]["hand"], "left")
        self.assertEqual(ws.task_articulation("open_drawer")["start"], 0.)
        self.assertEqual(ws.task_articulation("close_drawer")["start"], .12)
        self.assertIsNone(ws.task_articulation("cup_to_tray"))
        self.assertEqual(ws.task_objects("cup_to_tray"), ["cup", "tray"])

    def test_setup_starts_and_resets_at_the_task_start(self):
        for task, start in (("open_drawer", 0.), ("close_drawer", .12)):
            model, data, controller, _ = build(task=task)
            q = int(model.joint("drawer_slide").qposadr[0])
            self.assertAlmostEqual(data.qpos[q], start)
            # The drawer is really out by `start` (qpos0 stays 0 = closed).
            self.assertEqual(model.qpos0[q], 0.)
            np.testing.assert_allclose(data.geom("drawer_handle").xpos, ws.handle_center("drawer", start),
                                       atol=1e-9)
            data.qpos[q] = .05
            controller.reset(data)                       # what H does
            self.assertAlmostEqual(data.qpos[q], start)
            np.testing.assert_allclose(data.geom("drawer_handle").xpos, ws.handle_center("drawer", start),
                                       atol=1e-9)
        # Building for another task leaves qpos0 alone.
        model, data, _, _ = build(task="cup_to_tray")
        self.assertAlmostEqual(data.qpos[int(model.joint("drawer_slide").qposadr[0])], 0.)


class DrawerAssistTests(unittest.TestCase):
    def test_assist_holds_the_drawer_by_its_handle_only(self):
        import mujoco
        from grasp_assist import GraspAssist
        model, data, controller, hands = build(task="open_drawer")
        assist = GraspAssist(model, hands, ws.task_held_objects("open_drawer"))
        self.assertEqual(assist.handles, ["drawer"])
        self.assertEqual({key for key in assist.welds}, {("left", "drawer"), ("right", "drawer")})
        mujoco.mj_forward(model, data)
        measured = assist.contacts.measure(model, data)
        self.assertIn("hand_drawer_handle", measured)
        # A fist pressing the front (not the handle) never counts as holding it.
        touching = assist.touching(data)
        self.assertEqual(touching["left"]["drawer"], (False, False, False))


class DrawerRecorderTests(unittest.TestCase):
    def test_articulated_episode_datasets_metadata_and_start_gate(self):
        import h5py
        from episode_recorder import EpisodeRecorder
        from test_episode_recorder import run
        model, data, controller, hands = build(task="close_drawer")
        q = int(model.joint("drawer_slide").qposadr[0])
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            recorder = EpisodeRecorder(model, controller, hands, record_dir=Path(tmp), task="close_drawer",
                                       source="scripted_demo", props=["drawer"], video=False, auto_label=True)
            self.assertIsNone(recorder.task_ready(data))
            for value, ready in ((.124, True), (.114, False), (.05, False)):
                data.qpos[q] = value
                self.assertEqual(recorder.task_ready(data) is None, ready, value)
            controller.reset(data)
            self.assertIsNone(recorder.task_ready(data))
            recorder.start(data)
            run(recorder, model, data, controller, 1.2)
            directory = recorder.stop(data, "user_stop")
            with h5py.File(Path(directory) / "episode.h5") as file:
                position = file["scene/joint/drawer_slide_pos"][...]
                self.assertEqual(file["scene/joint/drawer_slide_vel"].shape, position.shape)
                self.assertEqual(file["contacts/hand_drawer"].shape[1:], (2, 7))
                self.assertEqual(file["contacts/hand_drawer_handle"].shape[1:], (2, 7))
                self.assertEqual(file["scene/drawer_pose"].shape[1:], (7,))
                metadata = json.loads(file.attrs["metadata"])
            np.testing.assert_allclose(position, .12, atol=.002)
            stored = metadata["scene"]["articulation"]
            self.assertEqual({k: v for k, v in stored.items() if k not in ("handle_offset", "xy")},
                             {**ws.TASKS["close_drawer"]["articulation"], "range": [0., .12]})
            self.assertEqual(stored["xy"], list(ws.PROPS["drawer"]["xy"]))
            np.testing.assert_allclose(stored["handle_offset"], ws.handle_offset("drawer"), atol=1e-6)
            labels = metadata["labels"]
            self.assertEqual(labels["outcome"]["failure_reason"], "never_touched")


# -- labeler, synthetic arrays ---------------------------------------------------------
DT = .01


def episode(goal="open", seconds=5., touch=(1.5, 3.6), move=(2.0, 3.2), q_from=0., q_to=.12,
            groups=(1, 2, 3), handle=True, flicker=False, side=0):
    """Synthetic articulated episode: the `side` hand reaches, touches the drawer
    over `touch` (finger `groups`, on the handle if `handle`), moves the joint
    from q_from to q_to over `move`, lets go and backs away."""
    from episode_recorder import CONTACT_GROUPS
    t = np.arange(0, seconds, DT)
    n = len(t)
    q = np.interp(t, move, (q_from, q_to))
    qd = np.gradient(q, t)
    qd[np.abs(qd) < 1e-9] = 0
    handle_xyz = np.array([.30, .25, .655])
    drawer = np.tile(np.r_[handle_xyz + [.13, 0, 0], 1, 0, 0, 0], (n, 1))
    drawer[:, 0] -= q
    wrist = np.zeros((n, 2, 3))
    wrist[:, 1] = [.20, -.25, .75]
    approach = np.clip((t - 1.0) / .5, 0, 1)[:, None]
    hook = handle_xyz + [-.17, .01, .02]
    wrist[:, side] = (1 - approach) * np.array([.20, .25, .75]) + approach * hook
    wrist[:, side, 0] -= q - q_from
    away = np.clip((t - touch[1]) / .4, 0, 1)
    wrist[:, side, 0] -= .1 * away
    wrist[:, side, 2] += .05 * away
    contact = np.zeros((n, 2, len(CONTACT_GROUPS)), bool)
    on = (t >= touch[0]) & (t < touch[1])
    if flicker:   # 30 ms dropouts, shorter than the 0.1 s debounce
        on &= ~((t > touch[0] + .1) & ((np.round(t / DT) % 6) < 3))
    for g in groups:
        contact[on, side, g] = True
    # Palm down from home: wrist site +z (along the fingers) is world +x.
    quat = np.zeros((n, 2, 4))
    import mujoco
    mujoco.mju_mat2Quat(quat[0, 0], np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0.]]).ravel())
    quat[:] = quat[0, 0]
    arrays = {"time/sim": t, "robot/wrist_pos": wrist, "robot/wrist_quat": quat,
              "input/fresh": np.zeros((n, 2), bool),
              "scene/drawer_pose": drawer, "contacts/hand_drawer": contact,
              "contacts/arm_drawer": np.zeros((n, 2), bool),
              "contacts/hand_drawer_handle": contact if handle else np.zeros_like(contact),
              "scene/joint/drawer_slide_pos": q, "scene/joint/drawer_slide_vel": qd}
    task = "open_drawer" if goal == "open" else "close_drawer"
    metadata = {"task": task, "source": "scripted_demo",
                "scene": {"articulation": {**ws.TASKS[task]["articulation"], "range": [0., .12]}}}
    return arrays, metadata


def phases(labels):
    out = []
    for segment in labels["segments"]:
        if not out or out[-1] != segment["phase"]:
            out.append(segment["phase"])
    return out


class DrawerLabelTests(unittest.TestCase):
    def label(self, *args, **kwargs):
        from episode_labels import label_episode
        return label_episode(*episode(*args, **kwargs))

    def test_open_success(self):
        labels = self.label()
        outcome = labels["outcome"]
        self.assertTrue(outcome["success"], outcome)
        self.assertEqual(outcome["active_side"], "left")
        self.assertEqual(phases(labels), ["idle", "reach", "grasp", "actuate", "release", "retreat"])
        kinds = [event["kind"] for event in labels["events"]]
        for kind in ("first_touch", "actuate_start", "drawer_open", "release"):
            self.assertIn(kind, kinds)
        self.assertNotIn("drawer_closed", kinds)
        self.assertNotIn("regrasp", kinds)
        self.assertEqual(set(outcome["criteria"]), {"opened", "released", "settled"})
        self.assertGreater(outcome["confidence"], 0)
        self.assertEqual(labels["config"]["actuate_speed"], .01)

    def test_opened_but_still_holding(self):
        outcome = self.label(touch=(1.5, 5.0))["outcome"]
        self.assertEqual(outcome["failure_reason"], "not_released")

    def test_pulled_halfway(self):
        outcome = self.label(q_to=.06)["outcome"]
        self.assertEqual(outcome["failure_reason"], "not_opened")

    def test_close_success_by_pushing_the_front(self):
        labels = self.label(goal="closed", q_from=.12, q_to=0., groups=(5,), handle=False)
        self.assertTrue(labels["outcome"]["success"], labels["outcome"])
        self.assertEqual(phases(labels), ["idle", "reach", "actuate", "release", "retreat"])
        kinds = [event["kind"] for event in labels["events"]]
        self.assertIn("drawer_closed", kinds)
        self.assertEqual(set(labels["outcome"]["criteria"]), {"closed", "released", "settled"})

    def test_close_not_far_enough(self):
        outcome = self.label(goal="closed", q_from=.12, q_to=.03, groups=(5,), handle=False)["outcome"]
        self.assertEqual(outcome["failure_reason"], "not_closed")

    def test_never_touched(self):
        outcome = self.label(groups=(), q_to=0.)["outcome"]
        self.assertEqual(outcome["failure_reason"], "never_touched")

    def test_flickering_handle_contact_adds_no_segments(self):
        clean, flicker = self.label(), self.label(flicker=True)
        self.assertEqual([s["phase"] for s in flicker["segments"]], [s["phase"] for s in clean["segments"]])
        self.assertTrue(flicker["outcome"]["success"])

    def test_actuate_is_appended_to_phases(self):
        from episode_labels import PHASES
        self.assertEqual(PHASES[:9], ("idle", "reach", "grasp", "lift", "transport", "place", "release",
                                      "retreat", "recover"))
        self.assertEqual(PHASES[9], "actuate")

    def test_old_metadata_without_articulation_falls_back_to_tasks(self):
        from episode_labels import label_episode
        arrays, metadata = episode()
        del metadata["scene"]
        self.assertTrue(label_episode(arrays, metadata)["outcome"]["success"])


class ArticulationMarginTests(unittest.TestCase):
    """Part A (round 2): margins relative to the travel left on each side of the threshold."""
    def margin(self, value, goal="open"):
        from episode_labels import travel_margin
        threshold = .7 * .12 if goal == "open" else .01
        return travel_margin(value, threshold, 0., .12)

    def test_open_margins(self):
        # (x - t) / (high - t): 0.116 m is 0.032 past 0.084 with 0.036 of room = 0.89
        # (the old |x - t| / t gave 0.38); the end stop scores 1.
        self.assertAlmostEqual(self.margin(.116), .032 / .036)
        self.assertGreater(self.margin(.117), .9)
        self.assertEqual(self.margin(.12), 1.)
        self.assertEqual(self.margin(.125), 1.)              # clipped
        self.assertLess(self.margin(.0845), .02)              # just over the threshold
        self.assertAlmostEqual(self.margin(.042), .5)          # failing halfway: (t - x) / t
        self.assertEqual(self.margin(0.), 1.)                  # failing by the whole threshold

    def test_close_margins(self):
        self.assertEqual(self.margin(0., "closed"), 1.)
        self.assertAlmostEqual(self.margin(.005, "closed"), .5)
        self.assertLess(self.margin(.0101, "closed"), .01)
        self.assertAlmostEqual(self.margin(.065, "closed"), .5)   # failing: (x - t) / (high - t)

    def test_labels_use_it(self):
        from episode_labels import label_episode
        opened = label_episode(*episode(q_to=.12))["outcome"]
        self.assertEqual(opened["margins"]["opened"], 1.)
        self.assertGreaterEqual(opened["confidence"], .9)
        halfway = label_episode(*episode(q_to=.06))["outcome"]
        self.assertAlmostEqual(halfway["margins"]["opened"], (.084 - .06) / .084)
        closed = label_episode(*episode(goal="closed", q_from=.12, q_to=0., groups=(5,), handle=False))["outcome"]
        self.assertEqual(closed["margins"]["closed"], 1.)



def is_subsequence(wanted, sequence):
    remaining = iter(sequence)
    return all(phase in remaining for phase in wanted)


class ScriptedDrawerTests(unittest.TestCase):
    """Acceptance: both scripted demos label SUCCESS with default settings (video off)."""
    def run_task(self, task):
        from scripted_drawer import run
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            directory, labels, script = run(task, folder, video=False)
            self.assertTrue((Path(directory) / "episode.h5").exists())
            with open(Path(directory) / "episode.json") as file:
                metadata = json.load(file)
        self.assertEqual(metadata["source"], "scripted_demo")
        self.assertFalse(metadata["grasp_assist"])
        self.assertLess(script.max_reach_error, 1e-9)      # never outside the operator's limits
        return labels

    def test_open_drawer_labels_success(self):
        labels = self.run_task("open_drawer")
        self.assertTrue(labels["outcome"]["success"], labels["outcome"])
        self.assertEqual(labels["outcome"]["active_side"], "left")
        self.assertGreaterEqual(labels["outcome"]["confidence"], .9)
        self.assertTrue(is_subsequence(["reach", "grasp", "actuate", "release", "retreat"], phases(labels)),
                        phases(labels))

    def test_close_drawer_labels_success(self):
        labels = self.run_task("close_drawer")
        self.assertTrue(labels["outcome"]["success"], labels["outcome"])
        self.assertTrue(is_subsequence(["reach", "actuate", "release", "retreat"], phases(labels)),
                        phases(labels))



class DrawerStudioReplayTests(unittest.TestCase):
    def test_studio_offers_the_drawer_tasks(self):
        from studio.session import tasks
        self.assertIn("open_drawer", tasks())
        self.assertIn("close_drawer", tasks())

    def test_friendly_reasons_and_phase_strip(self):
        from studio.episodes import friendly_reason, phase_strip
        self.assertEqual(friendly_reason("not_opened", True), "drawer not open far enough")
        self.assertEqual(friendly_reason("not_closed", True), "drawer not fully closed")
        self.assertEqual(friendly_reason("never_touched", True), "never touched the drawer")
        self.assertEqual(friendly_reason("never_touched"), "never touched the cup")   # unchanged
        strip = phase_strip([{"phase": p, "start_t": a, "end_t": b} for p, a, b in
                             (("idle", 0, 1), ("reach", 1, 2), ("grasp", 2, 2.5), ("actuate", 2.5, 5),
                              ("release", 5, 5.2), ("retreat", 5.2, 6))])
        self.assertEqual(strip, "reach 1.0 s · grasp 0.5 s · actuate 2.5 s · release · retreat")
        timeline = (Path(__file__).parent / "studio" / "static" / "timeline.js").read_text()
        self.assertIn("actuate:", timeline)

    def test_reset_step_follows_the_drawer(self):
        from arm_control import SIDES, WristMapper
        from episode_recorder import EpisodeRecorder
        from view_dual_arms import control_status
        model, data, controller, hands = build(task="open_drawer")
        q = int(model.joint("drawer_slide").qposadr[0])
        with tempfile.TemporaryDirectory() as tmp:
            recorder = EpisodeRecorder(model, controller, hands, record_dir=Path(tmp), task="open_drawer",
                                       props=["drawer"], video=False)
            status = lambda: control_status(data, {s: False for s in SIDES}, WristMapper(), controller,
                                            recorder=recorder, workspace=True)["cup_at_start"]
            self.assertTrue(status())
            data.qpos[q] = .05
            self.assertFalse(status())
            controller.reset(data)
            self.assertTrue(status())

    def test_replay_rebuilds_the_drawer_from_metadata(self):
        import subprocess
        import sys
        from replay_demo import episode_model
        from scripted_drawer import run
        with tempfile.TemporaryDirectory() as folder:
            with contextlib.redirect_stdout(io.StringIO()):
                directory, labels, _ = run("open_drawer", folder, video=False)
            path = Path(directory) / "episode.h5"
            result = subprocess.run([sys.executable, str(Path(__file__).with_name("replay_demo.py")), str(path),
                                     "--headless"], capture_output=True, text=True, timeout=300)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Replay finished", result.stdout)
            self.assertIn("actuate", result.stdout)
            metadata = json.loads((Path(directory) / "episode.json").read_text())
        self.assertEqual(metadata["scene"]["articulation"]["xy"], list(ws.PROPS["drawer"]["xy"]))
        # Moved in the code since recording: replay still puts it where it was recorded.
        recorded = tuple(ws.PROPS["drawer"]["xy"])
        ws.PROPS["drawer"]["xy"] = (recorded[0] + .05, recorded[1])
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                model = episode_model(metadata)
        finally:
            ws.PROPS["drawer"]["xy"] = recorded
        np.testing.assert_allclose(model.body("drawer_cabinet").pos[:2], recorded)


if __name__ == "__main__":
    unittest.main()
