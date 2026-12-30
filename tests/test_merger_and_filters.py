from __future__ import annotations

import ast
import math
import unittest

from synergy_opt.conservative_filters import (
    Filter_1_NoInteraction,
    Filter_3_Single10,
    Filter_6_Ours_Conservative,
    classify_oracle_interactions,
    evaluate_filter_against_oracle,
    has_coupling_or_pending_risk,
)
from synergy_opt.patch_merger import CandidatePatch, is_pending_upstream_patch, merge_patches


def evaluation(g, wall=0.1, n=None, rss=1000, se=0.0):
    return {"speedup_score": g, "eval_wall_seconds": wall, "n": n, "peak_rss_kb": rss, "log_time_se": se}


class MergerAndFiltersTests(unittest.TestCase):
    def test_disjoint_solver_methods_merge_deterministically(self) -> None:
        base = """
class Solver:
    def solve(self, problem):
        return problem['x']
"""
        patch_a = """
class Solver:
    def __init__(self):
        self._aux = self._build_aux()
    def _build_aux(self):
        return 2
"""
        patch_b = """
class Solver:
    def solve(self, problem):
        return problem['x'] + self._aux
"""
        result = merge_patches(
            base,
            [
                CandidatePatch("b", "core_compute", "blind", patch_b),
                CandidatePatch("a", "data_init", "targeted", patch_a),
            ],
        )
        self.assertTrue(result.merged)
        self.assertEqual(result.merge_method, "ast_disjoint")
        self.assertEqual(result.ordered_patch_ids, ["a", "b"])
        ast.parse(result.source_code)
        namespace = {}
        exec(result.source_code, namespace)
        self.assertEqual(namespace["Solver"]().solve({"x": 3}), 5)

    def test_conflict_uses_resolver_or_structured_status(self) -> None:
        base = "def solve(problem):\n    return 1\n"
        first = "def solve(problem):\n    return 2\n"
        second = "def solve(problem):\n    return 3\n"
        patches = [CandidatePatch("a", "core_compute", "blind", first), CandidatePatch("b", "core_compute", "targeted", second)]
        unresolved = merge_patches(base, patches)
        self.assertFalse(unresolved.merged)
        self.assertEqual(unresolved.merge_method, "conflict_unresolved")
        resolved = merge_patches(base, patches, lambda *_: "def solve(problem):\n    return 5\n")
        self.assertTrue(resolved.merged)
        self.assertEqual(resolved.merge_method, "llm_fusion")

    def test_complete_sources_ignore_unchanged_definitions_and_chain_three_patches(self) -> None:
        base = """
def helper(value):
    return value
class Solver:
    def solve(self, problem):
        return problem['x']
"""
        patch_a = """
def helper(value):
    return value
class Solver:
    def __init__(self):
        self._aux = 2
    def _build_aux(self):
        return self._aux
    def solve(self, problem):
        return problem['x']
"""
        patch_b = """
def helper(value):
    return value
class Solver:
    def solve(self, problem):
        return problem['x'] + 2
"""
        patch_c = """
def helper(value):
    return value
class Solver:
    def extra(self):
        return 4
    def solve(self, problem):
        return problem['x']
"""
        result = merge_patches(base, [CandidatePatch("a", "data_init", "blind", patch_a), CandidatePatch("b", "core_compute", "blind", patch_b)])
        self.assertTrue(result.merged)
        self.assertEqual(result.merge_method, "ast_disjoint")
        namespace = {}
        exec(result.source_code, namespace)
        self.assertEqual(namespace["Solver"]().solve({"x": 3}), 5)
        chained = merge_patches(base, [CandidatePatch("a", "data_init", "blind", patch_a), CandidatePatch("b", "core_compute", "blind", patch_b), CandidatePatch("c", "cache_reuse", "blind", patch_c)])
        self.assertTrue(chained.merged)
        self.assertIn("def extra", chained.source_code)

    def test_pending_upstream_patch_detection(self) -> None:
        baseline_profile = {"functions": [{"function": "solve", "ncalls": 10, "tottime": 1.0}]}
        patch_profile = {"functions": [{"function": "solve", "ncalls": 10, "tottime": 1.0}, {"function": "_build", "ncalls": 1, "tottime": 0.4}], "written_attrs": {"_aux"}}
        patch = CandidatePatch("upstream", "data_init", "blind", "", profile_result=patch_profile, metadata={"speedup_score": -0.1})
        self.assertTrue(is_pending_upstream_patch(patch, baseline_profile, patch_profile))
        slow = CandidatePatch("slow", "core_compute", "blind", "", profile_result={"functions": [{"function": "solve", "ncalls": 100, "tottime": 2.0}]}, metadata={"speedup_score": -0.1})
        self.assertFalse(is_pending_upstream_patch(slow, baseline_profile, slow.profile_result))

    def _combo(self, combo_id, patches, n3, n10, n30, full):
        return {
            "combo_id": combo_id,
            "patches": patches,
            "n_full": 100,
            "probe_results": {
                "n_3": evaluation(n3, 0.2, 3),
                "n_10": evaluation(n10, 0.3, 10),
                "n_30": evaluation(n30, 0.4, 30, rss=2000),
                "n_full": evaluation(full, 2.0, 100),
            },
        }

    def test_filter_cost_and_cross_valley_recall(self) -> None:
        negative = CandidatePatch("A", "core_compute", "blind", "", evaluation_results={"n_full": evaluation(-0.2)}, metadata={"speedup_score": -0.2})
        positive = CandidatePatch("B", "cache_reuse", "blind", "", evaluation_results={"n_full": evaluation(0.1)}, metadata={"speedup_score": 0.1})
        c = CandidatePatch("C", "core_compute", "blind", "", evaluation_results={"n_full": evaluation(0.8)}, metadata={"speedup_score": 0.8})
        d = CandidatePatch("D", "cache_reuse", "blind", "", evaluation_results={"n_full": evaluation(0.4)}, metadata={"speedup_score": 0.4})
        valley = self._combo("A+B", [negative, positive], -0.5, -0.4, 0.9, 1.5)
        ordinary = self._combo("C+D", [c, d], 0.6, 0.4, 0.3, 1.0)
        no_interaction = Filter_1_NoInteraction([valley, ordinary], K=1)
        single10 = Filter_3_Single10([valley, ordinary], K=1)
        conservative = Filter_6_Ours_Conservative([valley, ordinary], K=1, baseline_rss_kb=1000)
        self.assertEqual(no_interaction.top_k_ids, ["C+D"])
        self.assertEqual(single10.top_k_ids, ["C+D"])
        self.assertEqual(conservative.champion_recall, 1.0)
        cost = evaluate_filter_against_oracle("Filter_3_Single10", [valley, ordinary], K=1, oracle_all_combos_full_wall_seconds=4.0)
        self.assertAlmostEqual(cost.filter_eval_seconds, 0.6 + 2.0)

    def test_probe_reads_scales_alias(self) -> None:
        from synergy_opt.conservative_filters import _probe

        result = evaluation(0.25, wall=0.2, n=10)
        self.assertIs(_probe({"scales": {"n_10": result}}, "n_10"), result)

    def test_low_risk_reserve_channel(self) -> None:
        risky = CandidatePatch("R", "core_compute", "blind", "", evaluation_results={"n_full": evaluation(0.3)}, metadata={"speedup_score": -0.1, "rss_delta_kb": 100000})
        safe1 = CandidatePatch("S1", "cache_reuse", "blind", "", evaluation_results={"n_full": evaluation(0.9)}, metadata={"speedup_score": 0.4})
        safe2 = CandidatePatch("S2", "cache_reuse", "blind", "", evaluation_results={"n_full": evaluation(0.2)}, metadata={"speedup_score": 0.2})
        combos = [self._combo("risky", [risky], 0.8, 0.7, -0.8, 0.3), self._combo("safe1", [safe1], 0.5, 0.4, 0.5, 0.9), self._combo("safe2", [safe2], 0.3, 0.2, 0.1, 0.2)]
        result = Filter_6_Ours_Conservative(combos, K=2, baseline_rss_kb=1000)
        self.assertIn("safe1", result.top_k_ids)

    def test_filter6_probe_cost_and_bounded_memory_protection(self) -> None:
        slow_patch = CandidatePatch("slow", "core_compute", "blind", "", evaluation_results={"n_full": evaluation(-1.0)}, metadata={"speedup_score": -1.0, "rss_delta_kb": 10_000_000})
        good_patch = CandidatePatch("good", "cache_reuse", "blind", "", evaluation_results={"n_full": evaluation(0.4)}, metadata={"speedup_score": 0.4})
        slow = self._combo("slow", [slow_patch], -1.2, -1.2, -1.2, -1.0)
        slow["probe_results"]["n_30"]["peak_rss_kb"] = 10_000_000
        good = self._combo("good", [good_patch], 0.2, 0.3, 0.4, 0.4)
        result = Filter_6_Ours_Conservative([slow, good], K=1, baseline_rss_kb=1000)
        self.assertEqual(result.top_k_ids, ["good"])
        self.assertAlmostEqual(result.filter_eval_seconds, 2 * (0.2 + 0.3 + 0.4) + 2.0)

    def test_invalid_full_scale_combo_cannot_win_champion_or_score_zero(self) -> None:
        crashing_patch = CandidatePatch(
            "crashing",
            "core_compute",
            "blind",
            "",
            evaluation_results={"n_full": {"valid": False, "speedup_score": None, "eval_wall_seconds": 2.0}},
            metadata={"speedup_score": 1.3},
        )
        effective_patch = CandidatePatch(
            "effective",
            "cache_reuse",
            "blind",
            "",
            evaluation_results={"n_full": evaluation(0.20, wall=2.0)},
            metadata={"speedup_score": 0.20},
        )
        crashing = self._combo("crashing", [crashing_patch], 1.3, 1.3, 1.3, None)
        crashing["probe_results"]["n_3"] = {"valid": False, "speedup_score": None, "eval_wall_seconds": 0.2, "n": 3}
        crashing["probe_results"]["n_10"] = {"valid": False, "speedup_score": None, "eval_wall_seconds": 0.3, "n": 10}
        crashing["probe_results"]["n_30"] = {"valid": False, "speedup_score": None, "eval_wall_seconds": 0.4, "n": 30}
        crashing["full_result"] = {"valid": False, "speedup_score": None, "eval_wall_seconds": 2.0}
        effective = self._combo("effective", [effective_patch], 0.2, 0.1, 0.0, 0.20)
        result = Filter_3_Single10([crashing, effective], K=1)
        self.assertEqual(result.champion_id, "effective")
        self.assertEqual(result.top_k_ids, ["effective"])
        self.assertEqual(result.normalized_speedup_regret, 0.0)
        self.assertEqual(result.metadata["full_retest_count"], 1)
        self.assertEqual(result.champion_recall, 1.0)

    def test_fdr_interaction_labels(self) -> None:
        rows = [
            {"combo_id": "real", "combo_g": 0.3, "single_g": [0.05, 0.05], "combo_se": 0.01},
            {"combo_id": "inefficient", "combo_g": 0.2, "single_g": [0.3, -0.2], "combo_se": 0.01},
            {"combo_id": "noise", "combo_g": 0.01, "single_g": [0.0, 0.0], "combo_se": 1.0},
        ]
        result = classify_oracle_interactions(rows)
        labels = {row["combo_id"]: row["label"] for row in result}
        self.assertEqual(labels["real"], "effective_positive_synergy")
        self.assertEqual(labels["inefficient"], "inefficient_synergy")
        self.assertEqual(labels["noise"], "approx_independent")


if __name__ == "__main__":
    unittest.main()

