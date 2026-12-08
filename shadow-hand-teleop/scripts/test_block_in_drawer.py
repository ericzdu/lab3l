"""HOL-50 round 2: block_in_drawer (open, put the block in, close), headless.

Scene and layout, reach, the ordered-step labeler on synthetic arrays, the
recorder, and the scripted demo.
"""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import mujoco
import numpy as np

import workspace_scene as ws
from check_reach import MIN_CLEARANCE, block_in_drawer_report, drawer_extended_outline
from view_dual_arms import advance_physics, setup


def build(task):
    with ws.task_layout(task):
        return setup("human", workspace=True, props=ws.task_props(task), task=task)


class TaskAndLayoutTests(unittest.TestCase):
    def test_task_specs(self):
        self.assertEqual(ws.task_steps("block_in_drawer"), ["open_drawer", "block_to_drawer", "close_drawer"])
        self.assertTrue(ws.TASKS["block_in_drawer"]["ordered"])
        self.assertEqual(ws.task_props("block_in_drawer"), ["drawer", "block"])
        self.assertEqual(ws.task_held_objects("block_in_drawer"), ["drawer", "block"])
        self.assertEqual(ws.task_starts("block_in_drawer"), {"block": ws.DRAWER_BLOCK_START})
        # The compound task starts with the drawer closed (open_drawer's start);
        # block_to_drawer alone starts with it open. Neither is an open/close task.
        self.assertEqual(ws.task_scene_articulation("block_in_drawer")["start"], 0.)
        self.assertEqual(ws.task_scene_articulation("block_to_drawer")["start"], .12)
        self.assertIsNone(ws.task_articulation("block_in_drawer"))
        self.assertIsNone(ws.task_articulation("block_to_drawer"))
        self.assertIsNone(ws.task_scene_articulation("set_the_table"))

    def test_task_layout_moves_the_block_and_restores_it(self):
        default = ws.PROPS["block"]["xy"]
        with ws.task_layout("block_in_drawer"):
            self.assertEqual(ws.PROPS["block"]["xy"], ws.DRAWER_BLOCK_START)
            np.testing.assert_allclose(ws.object_start("block")[:2], ws.DRAWER_BLOCK_START)
            # The footprint checks pass with the block at its task spot.
            self.assertEqual(ws.expand_props(["drawer", "block"]), ["drawer", "block"])
        self.assertEqual(ws.PROPS["block"]["xy"], default)
        self.assertEqual(ws.task_starts("block_to_plate"), {})

    def test_block_clear_of_the_open_drawer_and_tray_and_in_reach(self):
        row = block_in_drawer_report()
        self.assertEqual(row["side"], "left")
        self.assertGreaterEqual(row["pick_clearance"], MIN_CLEARANCE)
        self.assertGreater(row["place_clearance"], 0.)        # never clipped while placing
        self.assertGreater(row["drawer_gap"], .03)
        self.assertGreater(row["tray_gap"], .03)
        x0, x1, y0, y1 = drawer_extended_outline()
        self.assertAlmostEqual(x0, ws.handle_center("drawer", .12)[0] - .006)


class FitTests(unittest.TestCase):
    def test_block_fits_and_rides_in_and_out_with_the_drawer(self):
        """A 5 cm block resting in the open drawer: under the cabinet top when shut, and moves with it."""
        model, data, controller, hands = build("block_to_drawer")
        q = int(model.joint("drawer_slide").qposadr[0])
        free = int(model.joint("block_free").qposadr[0])
        center, half = ws.drawer_interior("drawer")
        self.assertLess(2 * ws.object_half_height("block"), ws.ARTICULATED["drawer"]["cabinet"][2]
                        - 2 * ws.ARTICULATED["drawer"]["wall"] - ws.ARTICULATED["drawer"]["clearance"]
                        - ws.ARTICULATED["drawer"]["drawer_wall"] - .02)
        # Exposed depth at full open takes the block with room to spare.
        self.assertGreater(.12 - ws.ARTICULATED["drawer"]["front"][0] - ws.ARTICULATED["drawer"]["drawer_wall"],
                           2 * ws.object_half_height("block") + .03)
        mujoco.mj_forward(model, data)
        rest = data.body("drawer").xpos + center + [-.047, -.03, ws.object_half_height("block") + .001]
        data.qpos[free:free + 3] = rest
        for _ in range(100):
            advance_physics(model, data, controller)
        local = data.body("block").xpos - data.body("drawer").xpos
        # Shut the drawer (as the close push does) and let it settle: the block goes in with it.
        for step in range(300):
            data.qpos[q] = max(0., .12 * (1 - step / 200))
            data.qvel[model.joint("drawer_slide").dofadr[0]] = 0
            advance_physics(model, data, controller)
        self.assertAlmostEqual(data.qpos[q], 0., places=3)
        np.testing.assert_allclose(data.body("block").xpos - data.body("drawer").xpos, local, atol=.01)
        top = ws.TABLE_TOP + ws.ARTICULATED["drawer"]["cabinet"][2] - ws.ARTICULATED["drawer"]["wall"]
        self.assertLess(data.body("block").xpos[2] + ws.object_half_height("block"), top - .02)


# -- labeler, synthetic arrays ---------------------------------------------------------
DT = .01
OPEN = (1.5, 4.0, 2.0, 3.5)       # touch on, touch off, move start, move end (s)
PLACE = (6.0, 10.0, 6.5, 9.5)     # touch on, touch off, lift off, set down (s)
CLOSE = (12.0, 14.5, 12.5, 14.0)


def compound(seconds=17., opened=True, placed=True, closed=True, hold_drawer=False, fell_out=False):
    """Synthetic block_in_drawer episode: open the drawer, carry the block in, close it."""
    from episode_recorder import CONTACT_GROUPS
    t = np.arange(0, seconds, DT)
    n = len(t)
    q = np.zeros(n)
    if opened:
        q = np.interp(t, OPEN[2:], (0., .12))
        if closed:
            q = np.where(t < CLOSE[2], q, np.interp(t, CLOSE[2:], (.12, 0.)))
    qd = np.gradient(q, t)
    qd[np.abs(qd) < 1e-9] = 0
    origin = ws.drawer_origin("drawer")
    drawer = np.tile(np.r_[origin, 1, 0, 0, 0], (n, 1))
    drawer[:, 0] -= q
    half = ws.object_half_height("block")
    start = np.r_[ws.DRAWER_BLOCK_START, ws.TABLE_TOP + half]
    inside_local = ws.drawer_interior("drawer")[0] + [-.047, -.03, half]
    block = np.tile(start, (n, 1))
    in_drawer = np.zeros(n, bool)
    if placed:
        lift, down = PLACE[2], PLACE[3]
        target = drawer[:, :3] + inside_local
        carry = np.clip((t - lift) / (down - lift), 0, 1)[:, None]
        arc = np.sin(np.pi * carry) * .12
        block = (1 - carry) * start + carry * target
        block[:, 2] += arc[:, 0]
        in_drawer = t >= down
        block[in_drawer] = target[in_drawer]
        if fell_out:   # knocked back onto the table during the close
            out = t >= CLOSE[2] + .3
            block[out] = np.r_[.20, .02, ws.TABLE_TOP + half]
            in_drawer &= ~out
    on_table = ~in_drawer & (np.abs(block[:, 2] - (ws.TABLE_TOP + half)) < 1e-6)
    linvel = np.gradient(block, t, axis=0)
    hand_drawer = np.zeros((n, 2, len(CONTACT_GROUPS)), bool)
    handle = np.zeros_like(hand_drawer)
    hand_block = np.zeros_like(hand_drawer)
    on = lambda a, b: (t >= a) & (t < b)
    grip = on(*OPEN[:2])
    for g in (1, 2, 3):
        handle[grip, 0, g] = hand_drawer[grip, 0, g] = True
    if placed:
        holding = on(*PLACE[:2])
        hand_block[holding, 0, 0] = hand_block[holding, 0, 1] = True
    if closed or hold_drawer:
        push = on(CLOSE[0], seconds if hold_drawer else CLOSE[1])
        hand_drawer[push, 0, 5] = True
    # The left wrist goes drawer -> block -> drawer -> home (palm down).
    wrist = np.tile([.20, .25, .75], (n, 2, 1)).astype(float)
    wrist[:, 1, 1] = -.25
    hook = ws.handle_center("drawer") + [-.17, .01, .02]
    for a, b, goal in ((1.0, 1.5, hook), (5.5, 6.0, start + [-.10, .035, .03]), (11.5, 12.0, hook)):
        k = np.clip((t - a) / (b - a), 0, 1)[:, None]
        wrist[:, 0] = np.where((t >= a)[:, None] & (t < b + 2.5)[:, None],
                               (1 - k) * wrist[:, 0] + k * goal, wrist[:, 0])
    quat = np.zeros((n, 2, 4))
    mujoco.mju_mat2Quat(quat[0, 0], np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0.]]).ravel())
    quat[:] = quat[0, 0]
    z = np.zeros((n, 2), bool)
    arrays = {"time/sim": t, "robot/wrist_pos": wrist, "robot/wrist_quat": quat, "input/fresh": z,
              "scene/drawer_pose": drawer, "contacts/hand_drawer": hand_drawer, "contacts/arm_drawer": z,
              "contacts/hand_drawer_handle": handle,
              "scene/joint/drawer_slide_pos": q, "scene/joint/drawer_slide_vel": qd,
              "scene/block_pose": np.c_[block, np.tile([1, 0, 0, 0], (n, 1))],
              "scene/block_linvel": linvel, "scene/block_angvel": np.zeros((n, 3)),
              "contacts/hand_block": hand_block, "contacts/arm_block": z,
              "contacts/block_table": on_table, "contacts/block_drawer": in_drawer,
              "contacts/block_tray": np.zeros(n, bool), "contacts/hand_hand": np.zeros(n, bool)}
    articulation = {**ws.task_scene_articulation("block_in_drawer"), "range": [0., .12],
                    "xy": list(ws.PROPS["drawer"]["xy"]), "handle_offset": list(ws.handle_offset("drawer"))}
    metadata = {"task": "block_in_drawer", "source": "scripted_demo",
                "scene": {"articulation": articulation, "starts": {"block": list(ws.DRAWER_BLOCK_START)}}}
    return arrays, metadata


def label(**kwargs):
    from episode_labels import label_episode
    return label_episode(*compound(**kwargs))


class OrderedLabelTests(unittest.TestCase):
    def test_full_success_with_steps_in_order(self):
        labels = label()
        outcome = labels["outcome"]
        self.assertTrue(outcome["success"], outcome)
        self.assertEqual(outcome["order"], ["open_drawer", "block_to_drawer", "close_drawer"])
        self.assertEqual([s["step"] for s in outcome["stretches"]], outcome["order"])
        for step, result in outcome["steps"].items():
            self.assertTrue(result["success"], (step, result))
        # Each stretch starts where the last ended; the first ends after the drawer
        # has been open and let go of for 0.5 s, the second after the block rests.
        stretches = outcome["stretches"]
        self.assertEqual(stretches[0]["start_sample"], 0)
        self.assertEqual(stretches[1]["start_sample"], stretches[0]["end_sample"])
        self.assertEqual(stretches[2]["end_sample"], len(labels["phase"]))
        self.assertTrue(4.0 < stretches[0]["end_t"] < 5.0, stretches[0])
        self.assertTrue(10.0 < stretches[1]["end_t"] < 11.0, stretches[1])
        self.assertEqual(set(outcome["criteria"]), {"block_in_drawer", "block_released", "block_settled",
                                                    "drawer_closed", "drawer_released", "drawer_settled"})
        self.assertGreater(outcome["confidence"], .9)
        steps = {segment["step"] for segment in labels["segments"]}
        self.assertEqual(steps, set(outcome["order"]))
        phases = [segment["phase"] for segment in labels["segments"]]
        self.assertIn("actuate", phases)
        self.assertIn("transport", phases)

    def test_block_left_on_the_table(self):
        outcome = label(placed=False)["outcome"]
        self.assertEqual(outcome["failure_reason"], "block_not_in_drawer")
        self.assertEqual(outcome["steps"]["block_to_drawer"]["outcome"], "failure")
        self.assertEqual(outcome["steps"]["close_drawer"]["outcome"], "not_reached")

    def test_block_in_but_drawer_left_open(self):
        outcome = label(closed=False)["outcome"]
        self.assertEqual(outcome["failure_reason"], "drawer_not_closed")
        self.assertTrue(outcome["criteria"]["block_in_drawer"])

    def test_drawer_never_opened(self):
        outcome = label(opened=False, placed=False, closed=False)["outcome"]
        self.assertEqual(outcome["failure_reason"], "drawer_not_opened")
        self.assertEqual(outcome["order"], ["open_drawer"])

    def test_still_holding_at_the_end(self):
        outcome = label(hold_drawer=True)["outcome"]
        self.assertEqual(outcome["failure_reason"], "not_released")

    def test_block_fell_out(self):
        outcome = label(fell_out=True)["outcome"]
        self.assertEqual(outcome["failure_reason"], "block_fell_out")

    def test_never_touched(self):
        from episode_labels import label_episode
        arrays, metadata = compound(opened=False, placed=False, closed=False)
        arrays["contacts/hand_drawer"][:] = False
        arrays["contacts/hand_drawer_handle"][:] = False
        self.assertEqual(label_episode(arrays, metadata)["outcome"]["failure_reason"], "never_touched")

    def test_needed_keys_cover_both_kinds_of_step(self):
        from episode_labels import needed
        arrays, metadata = compound()
        keys = needed(metadata)
        self.assertEqual(set(keys) - set(arrays), set())
        for key in ("scene/joint/drawer_slide_pos", "contacts/hand_drawer_handle", "contacts/block_drawer",
                    "scene/block_pose"):
            self.assertIn(key, keys)

    def test_unordered_steps_are_unaffected(self):
        from episode_labels import step_metadata
        metadata = {"task": "set_the_table", "scene": {"scene_version": 2}}
        self.assertEqual(step_metadata(metadata, "apple_to_plate"), {**metadata, "task": "apple_to_plate"})
        self.assertNotIn("ordered", ws.TASKS["set_the_table"])


class RecorderTests(unittest.TestCase):
    def test_records_joint_and_block_and_gates_on_both(self):
        import h5py
        from episode_recorder import EpisodeRecorder
        from test_episode_recorder import run
        with ws.task_layout("block_in_drawer"):
            model, data, controller, hands = setup("human", workspace=True,
                                                   props=ws.task_props("block_in_drawer"), task="block_in_drawer")
            q = int(model.joint("drawer_slide").qposadr[0])
            free = int(model.joint("block_free").qposadr[0])
            self.assertAlmostEqual(data.qpos[q], 0.)
            np.testing.assert_allclose(data.qpos[free:free + 2], ws.DRAWER_BLOCK_START)
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                recorder = EpisodeRecorder(model, controller, hands, record_dir=Path(tmp), task="block_in_drawer",
                                           source="scripted_demo", props=ws.task_props("block_in_drawer"),
                                           video=False, auto_label=True)
                mujoco.mj_forward(model, data)
                self.assertIsNone(recorder.task_ready(data))
                data.qpos[q] = .02                             # drawer pulled out
                self.assertIsNotNone(recorder.task_ready(data))
                controller.reset(data)                         # H
                self.assertIsNone(recorder.task_ready(data))
                data.qpos[free] += .05                         # block moved
                mujoco.mj_forward(model, data)
                self.assertIsNotNone(recorder.task_ready(data))
                controller.reset(data)
                mujoco.mj_forward(model, data)
                self.assertIsNone(recorder.task_ready(data))
                recorder.start(data)
                run(recorder, model, data, controller, 1.2)
                directory = recorder.stop(data, "user_stop")
                with h5py.File(Path(directory) / "episode.h5") as file:
                    for key in ("scene/joint/drawer_slide_pos", "scene/joint/drawer_slide_vel",
                                "contacts/hand_drawer_handle", "scene/block_pose", "contacts/block_drawer",
                                "scene/drawer_pose"):
                        self.assertIn(key, file)
                    metadata = json.loads(file.attrs["metadata"])
        scene = metadata["scene"]
        self.assertEqual(scene["articulation"]["goal"], "open")
        self.assertEqual(scene["starts"], {"block": list(ws.DRAWER_BLOCK_START)})
        self.assertEqual(metadata["labels"]["outcome"]["failure_reason"], "never_touched")



class ScriptedTests(unittest.TestCase):
    """Acceptance: the scripted block_in_drawer labels SUCCESS with its steps in order (video off)."""
    @classmethod
    def setUpClass(cls):
        from scripted_drawer import run
        cls.tmp = tempfile.TemporaryDirectory()
        with contextlib.redirect_stdout(io.StringIO()):
            cls.directory, cls.labels, cls.script = run("block_in_drawer", cls.tmp.name, video=False)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_labels_success_with_steps_in_order(self):
        outcome = self.labels["outcome"]
        self.assertTrue(outcome["success"], outcome)
        self.assertEqual(outcome["order"], ["open_drawer", "block_to_drawer", "close_drawer"])
        starts = [stretch["start_t"] for stretch in outcome["stretches"]]
        self.assertEqual(starts, sorted(starts))
        for step, result in outcome["steps"].items():
            self.assertTrue(result["success"], (step, result))
        self.assertEqual(outcome["active_side"], "left")
        self.assertLess(self.script.max_reach_error, 1e-9)       # never outside the operator's limits
        self.assertEqual(ws.PROPS["block"]["xy"], (.30, .27))      # the task layout was undone

    def test_studio_detail_and_replay_model(self):
        from replay_demo import episode_model
        from studio.episodes import detail, list_episodes
        row = detail(Path(self.directory))
        self.assertEqual(row["outcome"], "success")
        self.assertEqual([step["step"] for step in row["steps"]], ["open_drawer", "block_to_drawer", "close_drawer"])
        self.assertEqual({step["outcome"] for step in row["steps"]}, {"success"})
        self.assertIn("actuate", row["phase_strip"])
        self.assertEqual(list_episodes(self.tmp.name)["successes"], 1)
        with open(Path(self.directory) / "episode.json") as file:
            metadata = json.load(file)
        model = episode_model(metadata)
        self.assertEqual(model.joint("block_free").qposadr.size, 1)
        self.assertEqual(ws.PROPS["block"]["xy"], (.30, .27))


class StudioTests(unittest.TestCase):
    def test_picker_and_reasons(self):
        from studio.episodes import friendly_reason
        from studio.session import tasks
        self.assertIn("block_in_drawer", tasks())
        for reason, text in (("drawer_not_opened", "drawer never opened far enough"),
                             ("block_not_in_drawer", "block not put in the drawer"),
                             ("drawer_not_closed", "drawer not fully closed"),
                             ("block_fell_out", "block fell out of the drawer")):
            self.assertEqual(friendly_reason(reason, True, True), text)
        self.assertEqual(friendly_reason("never_touched", True, True), "never touched the drawer or block")
        self.assertEqual(friendly_reason("never_touched", True), "never touched the drawer")   # unchanged

    def test_steps_from_stretches_or_segments(self):
        from studio.episodes import steps_of
        from episode_labels import label_episode
        rows = steps_of(label_episode(*compound(placed=False)))
        self.assertEqual([(row["step"], row["outcome"]) for row in rows],
                         [("open_drawer", "success"), ("block_to_drawer", "fail"), ("close_drawer", "not reached")])
        self.assertIsNone(rows[2]["start_t"])
        # set_the_table (unordered): spans from the segments' "step".
        labels = {"outcome": {"steps": {"apple_to_plate": {"success": True}, "block_to_plate": {"success": False,
                                                                                               "failure_reason": "not_in_tray"}},
                              "order": ["apple_to_plate", "block_to_plate"]},
                  "segments": [{"step": "apple_to_plate", "start_t": 0., "end_t": 3.},
                               {"step": "block_to_plate", "start_t": 3., "end_t": 7.}]}
        rows = steps_of(labels)
        self.assertEqual([(row["start_t"], row["end_t"], row["outcome"]) for row in rows],
                         [(0., 3., "success"), (3., 7., "fail")])
        self.assertEqual(steps_of({"outcome": {}}), [])
        timeline = (Path(__file__).parent / "studio" / "static" / "timeline.js").read_text()
        self.assertIn("step-mark", timeline)
        page = (Path(__file__).parent / "studio" / "static" / "index.html").read_text()
        self.assertIn('id="step-results"', page)


if __name__ == "__main__":
    unittest.main()
