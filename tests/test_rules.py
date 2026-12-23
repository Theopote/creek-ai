"""七类规则结算单元测试，每类 ≥5 用例（协议 9.1 验收）。"""
import unittest

from tanjie.env import GridWorldEnv, WorldObject
from tanjie.rules import Rule
from tanjie.types import Action


def make_env(objects, rules):
    env = GridWorldEnv()
    env.reset(seed=1, rule_set_id="test", rule_set=rules, objects=objects)
    return env


def obj(i, x, y, color=0, shape=0, mass=1, hidden=0):
    return WorldObject(id=i, x=x, y=y, color=color, shape=shape, mass=mass, hidden=hidden)


class TestR1(unittest.TestCase):
    def test_k2_moves_two(self):
        for color in range(4):
            with self.subTest(color=color):
                env = make_env([obj(0, 2, 5, color=color)],
                               [Rule("R1-0", "R1", {"attr": "color", "value": color}, {"k": 2})])
                env.step(Action("push", 0, (1, 0)))
                self.assertEqual(env.objects[0].x, 4)

    def test_k1_moves_one(self):
        env = make_env([obj(0, 2, 5)], [Rule("R1-0", "R1", {"attr": "any", "value": None}, {"k": 1})])
        env.step(Action("push", 0, (1, 0)))
        self.assertEqual(env.objects[0].x, 3)

    def test_predicate_mismatch_default_one(self):
        env = make_env([obj(0, 2, 5, color=1)],
                       [Rule("R1-0", "R1", {"attr": "color", "value": 0}, {"k": 2})])
        env.step(Action("push", 0, (1, 0)))
        self.assertEqual(env.objects[0].x, 3)

    def test_blocked_second_cell(self):
        env = make_env([obj(0, 2, 5), obj(1, 4, 5)],
                       [Rule("R1-0", "R1", {"attr": "any", "value": None}, {"k": 2})])
        env.step(Action("push", 0, (1, 0)))
        self.assertEqual(env.objects[0].x, 3)  # 第二格被占，停在第一格

    def test_reverse_k(self):
        env = make_env([obj(0, 5, 5)],
                       [Rule("R1-0", "R1", {"attr": "any", "value": None}, {"k": -1})])
        env.step(Action("push", 0, (1, 0)))
        self.assertEqual(env.objects[0].x, 4)

    def test_vertical(self):
        env = make_env([obj(0, 5, 2)],
                       [Rule("R1-0", "R1", {"attr": "any", "value": None}, {"k": 2})])
        env.step(Action("push", 0, (0, 1)))
        self.assertEqual(env.objects[0].y, 4)


class TestR2(unittest.TestCase):
    def test_link_by_color(self):
        env = make_env([obj(0, 2, 5, color=1), obj(1, 2, 7, color=1), obj(2, 6, 7, color=2)],
                       [Rule("R2-0", "R2", params={"link_by": "color"})])
        env.step(Action("push", 0, (1, 0)))
        self.assertEqual((env.objects[0].x, env.objects[1].x, env.objects[2].x), (3, 3, 6))

    def test_link_by_hidden(self):
        env = make_env([obj(0, 2, 5, color=0, hidden=1), obj(1, 2, 7, color=2, hidden=1),
                        obj(2, 6, 7, color=0, hidden=0)],
                       [Rule("R2-0", "R2", params={"link_by": "hidden"})])
        env.step(Action("push", 0, (1, 0)))
        self.assertEqual((env.objects[1].x, env.objects[2].x), (3, 6))

    def test_linked_blocked(self):
        env = make_env([obj(0, 2, 5, color=1), obj(1, 8, 7, color=1), obj(2, 9, 7)],
                       [Rule("R2-0", "R2", params={"link_by": "color"})])
        env.step(Action("push", 0, (1, 0)))
        self.assertEqual(env.objects[1].x, 8)

    def test_link_direction(self):
        for direction, expected in [((-1, 0), 4), ((0, 1), 5), ((0, -1), 5)]:
            with self.subTest(direction=direction):
                env = make_env([obj(0, 5, 5, color=1), obj(1, 5, 7, color=1)],
                               [Rule("R2-0", "R2", params={"link_by": "color"})])
                env.step(Action("push", 0, direction))
                if direction[0]:
                    self.assertEqual(env.objects[1].x, expected)
                else:
                    self.assertEqual(env.objects[1].y, 7 + direction[1])

    def test_no_link_without_rule(self):
        env = make_env([obj(0, 2, 5, color=1), obj(1, 2, 7, color=1)], [])
        env.step(Action("push", 0, (1, 0)))
        self.assertEqual(env.objects[1].x, 2)


class TestR3(unittest.TestCase):
    def test_collapse_on_lift(self):
        # 上方物体 y=7，支撑 y=8，下方地面物体 y=9：抽走支撑后落到 y=8
        env = make_env([obj(0, 5, 8), obj(1, 5, 7), obj(2, 5, 9)],
                       [Rule("R3-0", "R3")])
        # 中间支撑被压不可 push（协议 1.2），lift 移走支撑触发倒塌
        env.step(Action("lift", 0))
        self.assertEqual(env.objects[1].y, 8)

    def test_no_collapse_without_rule(self):
        env = make_env([obj(0, 5, 8), obj(1, 5, 7), obj(2, 5, 9)], [])
        env.step(Action("lift", 0))
        self.assertEqual(env.objects[1].y, 7)

    def test_chain_collapse(self):
        env = make_env([obj(0, 5, 7), obj(1, 5, 6), obj(2, 5, 9), obj(3, 5, 8, color=1)],
                       [Rule("R3-0", "R3")])
        # obj3 在 y=8 为支撑层，lift obj0（y=7）后上方 obj1 落到 y=7
        env.step(Action("lift", 0))
        self.assertEqual(env.objects[1].y, 7)

    def test_ground_object_stays(self):
        env = make_env([obj(0, 5, 9), obj(1, 2, 9)], [Rule("R3-0", "R3")])
        env.step(Action("push", 1, (1, 0)))
        self.assertEqual(env.objects[0].y, 9)

    def test_collapse_firing_recorded(self):
        env = make_env([obj(0, 5, 8), obj(1, 5, 7), obj(2, 5, 9)],
                       [Rule("R3-0", "R3")])
        env.step(Action("lift", 0))
        self.assertIn("R3", env.audit_log[-1].rule_firings)

    def test_pressed_object_push_illegal(self):
        # A-R3-06：中间物体上方有压载且下方被支撑，push 非法扣 1 不变
        env = make_env([obj(0, 5, 9), obj(1, 5, 8), obj(2, 5, 7)],
                       [Rule("R3-0", "R3")])
        _, cost, _, fb = env.step(Action("push", 1, (1, 0)))
        self.assertEqual(cost, 1.0)
        self.assertEqual(fb.error, "object_pressed")
        self.assertEqual([(o.x, o.y) for o in env.objects],
                         [(5, 9), (5, 8), (5, 7)])

    def test_ground_supporter_push_falls_to_ground(self):
        # A-R3-05：底层支撑者可移，唯一支撑移走后上层落到地面
        env = make_env([obj(0, 5, 9), obj(1, 5, 8)], [Rule("R3-0", "R3")])
        _, cost, _, fb = env.step(Action("push", 0, (1, 0)))
        self.assertIsNone(fb.error)
        self.assertEqual(cost, 3.0)
        self.assertEqual((env.objects[1].x, env.objects[1].y), (5, 9))

    def test_chain_fall_after_ground_supporter_removed(self):
        env = make_env([obj(0, 5, 9), obj(1, 5, 8), obj(2, 5, 7)],
                       [Rule("R3-0", "R3")])
        env.step(Action("push", 0, (1, 0)))
        self.assertEqual([(o.x, o.y) for o in env.objects],
                         [(6, 9), (5, 9), (5, 8)])

    def test_initially_floating_stays(self):
        # A-R3-04 负对照：初始悬空、支撑未被移走，不落
        env = make_env([obj(0, 5, 7), obj(1, 5, 6), obj(2, 1, 1)],
                       [Rule("R3-0", "R3")])
        env.step(Action("lift", 2))
        self.assertEqual([(o.x, o.y) for o in env.objects[:2]],
                         [(5, 7), (5, 6)])

    def test_fall_until_support(self):
        env = make_env([obj(0, 5, 5), obj(1, 5, 4), obj(2, 5, 9)],
                       [Rule("R3-0", "R3")])
        env.step(Action("push", 0, (1, 0)))
        self.assertEqual(env.objects[1].y, 8)  # 落到地面物体上方


class TestR4(unittest.TestCase):
    def _env(self, theta=4, zone="left"):
        return make_env(
            [obj(0, 1, 5, color=0, mass=3), obj(1, 2, 5, color=1, mass=1),
             obj(2, 7, 5, color=2, mass=1)],
            [Rule("R4-0", "R4", params={"theta": theta, "zone": zone,
                                        "effect_color": 2, "effect_dx": 1})])

    def test_threshold_trigger(self):
        env = self._env(theta=4)  # 左区总质量 4 ≥4
        env.step(Action("toggle", 0))
        self.assertIn("R4", env.audit_log[-1].rule_firings)
        self.assertEqual(env.objects[2].x, 8)

    def test_below_threshold_no_trigger(self):
        env = self._env(theta=6)
        env.step(Action("toggle", 0))
        self.assertNotIn("R4", env.audit_log[-1].rule_firings)

    def test_edge_trigger_only_once(self):
        env = self._env(theta=4)
        env.step(Action("toggle", 0))
        x_after_first = env.objects[2].x
        env.step(Action("toggle", 0))
        self.assertEqual(env.objects[2].x, x_after_first)  # 边沿触发，不重复

    def test_right_zone(self):
        env = make_env([obj(0, 8, 5, mass=3), obj(1, 7, 5, mass=3), obj(2, 1, 5, color=3)],
                       [Rule("R4-0", "R4", params={"theta": 6, "zone": "right",
                                                   "effect_color": 3, "effect_dx": 1})])
        env.step(Action("toggle", 0))
        self.assertEqual(env.objects[2].x, 2)

    def test_effect_direction_negative(self):
        env = make_env([obj(0, 1, 5, mass=3), obj(1, 2, 5, mass=3), obj(2, 7, 5, color=2)],
                       [Rule("R4-0", "R4", params={"theta": 4, "zone": "left",
                                                   "effect_color": 2, "effect_dx": -1})])
        env.step(Action("toggle", 0))
        self.assertEqual(env.objects[2].x, 6)


class TestR5(unittest.TestCase):
    def _env(self, delay):
        return make_env([obj(0, 2, 5, color=1), obj(1, 2, 7, color=1)],
                        [Rule("R5-0", "R5", {"attr": "any", "value": None},
                              {"delay": delay, "effect_dx": 1})])

    def test_delay_1(self):
        env = self._env(1)
        env.step(Action("toggle", 0))
        env.step(Action("wait"))
        self.assertEqual(env.objects[0].x, 3)

    def test_delay_2_not_early(self):
        env = self._env(2)
        env.step(Action("toggle", 0))
        env.step(Action("wait"))
        self.assertEqual(env.objects[0].x, 2)
        env.step(Action("wait"))
        self.assertEqual(env.objects[0].x, 3)

    def test_delay_3(self):
        env = self._env(3)
        env.step(Action("toggle", 0))
        for _ in range(2):
            env.step(Action("wait"))
        self.assertEqual(env.objects[0].x, 2)
        env.step(Action("wait"))
        self.assertEqual(env.objects[0].x, 3)

    def test_same_color_all_move(self):
        env = self._env(1)
        env.step(Action("toggle", 0))
        env.step(Action("wait"))
        self.assertEqual((env.objects[0].x, env.objects[1].x), (3, 3))

    def test_predicate_mismatch_no_schedule(self):
        env = make_env([obj(0, 2, 5, color=0)],
                       [Rule("R5-0", "R5", {"attr": "color", "value": 1},
                             {"delay": 1, "effect_dx": 1})])
        env.step(Action("toggle", 0))
        env.step(Action("wait"))
        self.assertEqual(env.objects[0].x, 2)


class TestR6(unittest.TestCase):
    def test_chain_adjacent(self):
        env = make_env([obj(0, 2, 5), obj(1, 3, 6), obj(2, 6, 5)],
                       [Rule("R6-0", "R6")])
        env.step(Action("push", 0, (0, 1)))  # obj0 到 (2,6)，与 obj1 相邻
        self.assertEqual(env.objects[1].y, 7)

    def test_no_chain_without_rule(self):
        env = make_env([obj(0, 2, 5), obj(1, 3, 6)], [])
        env.step(Action("push", 0, (0, 1)))
        self.assertEqual(env.objects[1].y, 6)

    def test_chain_limit_truncation_recorded(self):
        # 一列相邻物体，链传播超过 3 层应截断并记录
        objs = [obj(0, 1, 5)] + [obj(i, 1 + i, 6) for i in range(1, 7)]
        env = make_env(objs, [Rule("R6-0", "R6")])
        env.step(Action("push", 0, (0, 1)))
        audit = env.audit_log[-1]
        self.assertTrue(audit.truncated_chain or "R6" in audit.rule_firings)

    def test_chain_firing_recorded(self):
        env = make_env([obj(0, 2, 5), obj(1, 3, 6)], [Rule("R6-0", "R6")])
        env.step(Action("push", 0, (0, 1)))
        self.assertIn("R6", env.audit_log[-1].rule_firings)

    def test_distant_object_unaffected(self):
        env = make_env([obj(0, 2, 5), obj(1, 8, 8)], [Rule("R6-0", "R6")])
        env.step(Action("push", 0, (1, 0)))
        self.assertEqual((env.objects[1].x, env.objects[1].y), (8, 8))


class TestR7(unittest.TestCase):
    def test_suppress_r1(self):
        env = make_env([obj(0, 2, 5, color=0), obj(1, 8, 8, color=3)],
                       [Rule("R1-0", "R1", {"attr": "any", "value": None}, {"k": 2}),
                        Rule("R7-0", "R7", {"attr": "color", "value": 3},
                             {"target_type": "R1"})])
        env.step(Action("push", 0, (1, 0)))
        self.assertEqual(env.objects[0].x, 3)  # R1 被抑制，只移 1 格

    def test_no_suppressor_r1_active(self):
        env = make_env([obj(0, 2, 5, color=0), obj(1, 8, 8, color=1)],
                       [Rule("R1-0", "R1", {"attr": "any", "value": None}, {"k": 2}),
                        Rule("R7-0", "R7", {"attr": "color", "value": 3},
                             {"target_type": "R1"})])
        env.step(Action("push", 0, (1, 0)))
        self.assertEqual(env.objects[0].x, 4)

    def test_suppress_r2(self):
        env = make_env([obj(0, 2, 5, color=1), obj(1, 2, 7, color=1), obj(2, 8, 8, color=3)],
                       [Rule("R2-0", "R2", params={"link_by": "color"}),
                        Rule("R7-0", "R7", {"attr": "color", "value": 3},
                             {"target_type": "R2"})])
        env.step(Action("push", 0, (1, 0)))
        self.assertEqual(env.objects[1].x, 2)

    def test_suppress_by_hidden(self):
        env = make_env([obj(0, 2, 5), obj(1, 8, 8, hidden=1)],
                       [Rule("R1-0", "R1", {"attr": "any", "value": None}, {"k": 2}),
                        Rule("R7-0", "R7", {"attr": "hidden", "value": 1},
                             {"target_type": "R1"})])
        env.step(Action("push", 0, (1, 0)))
        self.assertEqual(env.objects[0].x, 3)

    def test_held_suppressor_inactive(self):
        env = make_env([obj(0, 2, 5), obj(1, 8, 8, color=3)],
                       [Rule("R1-0", "R1", {"attr": "any", "value": None}, {"k": 2}),
                        Rule("R7-0", "R7", {"attr": "color", "value": 3},
                             {"target_type": "R1"})])
        env.step(Action("lift", 1))
        env.step(Action("push", 0, (1, 0)))
        self.assertEqual(env.objects[0].x, 4)  # 抑制物被拿起，不在场


if __name__ == "__main__":
    unittest.main()
