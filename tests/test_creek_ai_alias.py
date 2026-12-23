"""creek-ai 改名：creek_ai 别名包与 tanjie 等价、不破坏现有导入。"""
import sys
import unittest

import creek_ai
import tanjie


class TestCreekAiAlias(unittest.TestCase):
    def test_top_level_equivalence(self):
        for name in tanjie.__all__:
            self.assertIs(getattr(creek_ai, name), getattr(tanjie, name), name)
        self.assertEqual(creek_ai.__version__, tanjie.__version__)

    def test_submodules_same_object(self):
        import creek_ai.env
        import creek_ai.runner
        import tanjie.env
        import tanjie.runner
        self.assertIs(creek_ai.env, tanjie.env)
        self.assertIs(creek_ai.runner, tanjie.runner)
        self.assertIs(sys.modules["creek_ai.env"], sys.modules["tanjie.env"])

    def test_from_import_paths(self):
        from creek_ai import GridWorldEnv as CreekEnv
        from creek_ai.env import GridWorldEnv as CreekEnv2
        from tanjie import GridWorldEnv as TanjieEnv
        self.assertIs(CreekEnv, TanjieEnv)
        self.assertIs(CreekEnv2, TanjieEnv)

    def test_creek_agent_alias_same_class(self):
        self.assertIs(creek_ai.CreekAgent, tanjie.TanjieAgent)


if __name__ == "__main__":
    unittest.main()
