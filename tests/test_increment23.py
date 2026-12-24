"""增量 23：结构可塑性干预关贡献弱诊断——回滚撤销已提交结构缺陷。

试点 g C−F 干预配对中位 +0.000。轨迹诊断（pilot h §1）：
pooled 节点提交后，后续 conditional 候选沙盒被拒触发
rollback()，旧实现无条件恢复提交前快照，把已提交的 pooled
一并撤销，形成提交→拒绝→撤销→重提交循环。本文件钉住：
拒绝回滚只收费不撤销已提交结构；显式 restore_committed
才恢复快照；收费口径不变。
"""
import unittest

from tanjie import costs
from tanjie.modules import StructuralCausalModel, StructuralPlasticity
from tanjie.types import StructuralChangeProposal


def _passed_proposal(node):
    return StructuralChangeProposal(
        diff={"add_nodes": [node], "add_edges": [[node, "position"]]},
        justification="test",
        sandbox_validation_result={"passed": True,
                                   "reason": "holdout_improvement"})


class TestRollbackPreservesCommitted(unittest.TestCase):
    def test_rejection_rollback_keeps_committed_node(self):
        scm = StructuralCausalModel()
        plasticity = StructuralPlasticity(enabled=True)
        self.assertTrue(plasticity.commit(
            scm, _passed_proposal(StructuralCausalModel.POOLED_NODE)))
        self.assertIn(StructuralCausalModel.POOLED_NODE, scm.active_nodes)
        # 后续候选被拒的回滚：收费不变，已提交结构保留
        charge = plasticity.rollback(scm)
        self.assertEqual(charge, costs.ROLLBACK_ENERGY
                         + costs.compute_cost("rollback_compute"))
        self.assertIn(StructuralCausalModel.POOLED_NODE, scm.active_nodes)
        self.assertEqual(len(plasticity.versions), 1)  # 快照未被消费

    def test_repeated_rejections_do_not_undo_commit(self):
        scm = StructuralCausalModel()
        plasticity = StructuralPlasticity(enabled=True)
        plasticity.commit(
            scm, _passed_proposal(StructuralCausalModel.POOLED_NODE))
        for _ in range(3):
            plasticity.rollback(scm)
        self.assertIn(StructuralCausalModel.POOLED_NODE, scm.active_nodes)
        self.assertEqual(plasticity.rollback_count, 3)

    def test_explicit_restore_committed_restores_snapshot(self):
        scm = StructuralCausalModel()
        plasticity = StructuralPlasticity(enabled=True)
        plasticity.commit(
            scm, _passed_proposal(StructuralCausalModel.POOLED_NODE))
        plasticity.rollback(scm, restore_committed=True)
        self.assertNotIn(StructuralCausalModel.POOLED_NODE,
                         scm.active_nodes)
        self.assertEqual(len(plasticity.versions), 0)

    def test_rollback_without_versions_still_charges(self):
        scm = StructuralCausalModel()
        plasticity = StructuralPlasticity(enabled=True)
        charge = plasticity.rollback(scm, restore_committed=True)
        self.assertEqual(charge, costs.ROLLBACK_ENERGY
                         + costs.compute_cost("rollback_compute"))


if __name__ == "__main__":
    unittest.main()
