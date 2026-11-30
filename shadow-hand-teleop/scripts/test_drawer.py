"""HOL-50 drawer: model, placement and reach (headless)."""
import contextlib
import io
import unittest

import numpy as np

import workspace_scene as ws
from check_reach import MIN_CLEARANCE, drawer_clearance, drawer_path
from view_dual_arms import advance_physics, setup


def build(props=("drawer",)):
    with contextlib.redirect_stdout(io.StringIO()):
        return setup("human", workspace=True, props=list(props))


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
            if "articulation" not in ws.TASKS[task]:
                self.assertNotIn("drawer", ws.task_props(task), task)


if __name__ == "__main__":
    unittest.main()
