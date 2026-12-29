from __future__ import annotations

import importlib.util
import json
import tempfile
import textwrap
import unittest
from pathlib import Path

from synergy_opt.sandbox_profiler import evaluate_candidate, profile_candidate


class SandboxProfilerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        tasks = root / "AlgoTuneTasks"
        (tasks / "toy_task").mkdir(parents=True)
        (tasks / "__init__.py").write_text("")
        (tasks / "base.py").write_text(
            textwrap.dedent(
                """
                TASK_REGISTRY = {}
                class Task: pass
                def register_task(name):
                    def decorate(cls):
                        TASK_REGISTRY[name] = cls
                        return cls
                    return decorate
                """
            )
        )
        (tasks / "factory.py").write_text(
            textwrap.dedent(
                """
                import importlib
                from AlgoTuneTasks.base import TASK_REGISTRY
                def TaskFactory(name, **kwargs):
                    importlib.import_module(f"AlgoTuneTasks.{name}.{name}")
                    return TASK_REGISTRY[name](**kwargs)
                """
            )
        )
        (tasks / "toy_task" / "__init__.py").write_text("")
        (tasks / "toy_task" / "toy_task.py").write_text(
            textwrap.dedent(
                """
                from AlgoTuneTasks.base import Task, register_task
                @register_task("toy_task")
                class ToyTask(Task):
                    def generate_problem(self, n, random_seed=1):
                        return {"value": n + random_seed, "seed": random_seed}
                    def solve(self, problem):
                        return {"answer": problem["value"] * 2}
                    def is_solution(self, problem, solution):
                        return isinstance(solution, dict) and solution.get("answer") == problem["value"] * 2
                """
            )
        )
        self.root = root

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def evaluate(self, source: str, **kwargs):
        options = {
            "algotune_root": self.root,
            "task_name": "toy_task",
            "n": 4,
            "seeds": (101, 202, 303),
            "timeout_seconds": 5.0,
            "warmup_runs": 1,
            "timed_runs": 3,
        }
        options.update(kwargs)
        return evaluate_candidate(source, **options)

    def test_fast_candidate_has_positive_log_speedup(self) -> None:
        result = self.evaluate(
            "def solve(problem):\n    return {'answer': problem['value'] * 2}\n",
            baseline_seconds=0.1,
            cpu_cores=(39,),
        )
        self.assertTrue(result.valid)
        self.assertGreater(result.speedup_score, 0)
        self.assertGreater(result.median_seconds, 0)
        self.assertGreaterEqual(result.log_time_se, 0)
        self.assertGreater(result.eval_wall_seconds, result.median_seconds)

    def test_profile_finds_one_time_auxiliary_initialization(self) -> None:
        source = textwrap.dedent(
            """
            class Solver:
                def __init__(self):
                    self._build_aux_table()
                def _build_aux_table(self):
                    self._aux_table = {i: i * i for i in range(1000)}
                def solve(self, problem):
                    return {'answer': problem['value'] * 2 + self._aux_table[0]}
            """
        )
        result = profile_candidate(source, algotune_root=self.root, task_name="toy_task", n=4, seeds=(101,))
        self.assertTrue(result.valid)
        self.assertIn("_aux_table", result.written_attrs)
        auxiliary = [item for item in result.functions if item["function"] == "_build_aux_table"]
        self.assertTrue(auxiliary)
        self.assertEqual(auxiliary[0]["ncalls"], 1)
        self.assertGreaterEqual(auxiliary[0]["tottime"], 0)
        self.assertIn(("__init__", "_build_aux_table"), result.call_edges)
        self.assertFalse(any(edge[0] == "generate_problem" or edge[1] == "generate_problem" for edge in result.call_edges))
        self.assertFalse(any(edge[0] == "is_solution" or edge[1] == "is_solution" for edge in result.call_edges))

    def test_solver_initialization_is_inside_timing_window(self) -> None:
        source = textwrap.dedent(
            """
            import time
            class Solver:
                def __init__(self):
                    time.sleep(0.03)
                def solve(self, problem):
                    return {'answer': problem['value'] * 2}
            """
        )
        result = self.evaluate(source, warmup_runs=0, timed_runs=2)
        self.assertTrue(result.valid)
        self.assertGreater(result.median_seconds, 0.025)

    def test_peak_memory_isolated_between_children(self) -> None:
        large = "_payload = None\ndef solve(problem):\n    global _payload\n    _payload = bytearray(256 * 1024 * 1024)\n    return {'answer': problem['value'] * 2}\n"
        small = "def solve(problem):\n    return {'answer': problem['value'] * 2}\n"
        large_result = self.evaluate(large, warmup_runs=0, timed_runs=1)
        small_result = self.evaluate(small, warmup_runs=0, timed_runs=1)
        self.assertTrue(large_result.valid)
        self.assertTrue(small_result.valid)
        self.assertGreater(large_result.peak_rss_kb, small_result.peak_rss_kb + 80_000)

    def test_one_seed_error_is_validation_failed(self) -> None:
        source = textwrap.dedent(
            """
            def solve(problem):
                if problem['seed'] == 202:
                    return {'answer': -1}
                return {'answer': problem['value'] * 2}
            """
        )
        result = self.evaluate(source, warmup_runs=0, timed_runs=1)
        self.assertFalse(result.valid)
        self.assertEqual(result.status, "validation_failed")
        self.assertIn("202", result.error)

    def test_compile_and_runtime_errors_are_structured(self) -> None:
        syntax_result = self.evaluate("def solve(problem)\n    return {}\n", warmup_runs=0, timed_runs=1)
        self.assertFalse(syntax_result.valid)
        self.assertEqual(syntax_result.status, "compile_error")
        runtime_result = self.evaluate("def solve(problem):\n    raise RuntimeError('boom-root')\n", warmup_runs=0, timed_runs=1)
        self.assertFalse(runtime_result.valid)
        self.assertEqual(runtime_result.status, "runtime_error")
        self.assertIn("boom-root", runtime_result.error)

    def test_timeout_terminates_infinite_loop(self) -> None:
        result = self.evaluate("def solve(problem):\n    while True:\n        pass\n", timeout_seconds=0.3, warmup_runs=0, timed_runs=1)
        self.assertFalse(result.valid)
        self.assertEqual(result.status, "timeout")

    @unittest.skipUnless(
        (Path(__file__).parents[1] / "external" / "AlgoTune").is_dir()
        and importlib.util.find_spec("numpy") is not None
        and importlib.util.find_spec("networkx") is not None,
        "official AlgoTune integration dependencies are unavailable",
    )
    def test_stage_a_real_task_smoke(self) -> None:
        project_root = Path(__file__).parents[1]
        config = json.loads((project_root / "configs/protocols/task_splits_v1.json").read_text())
        entry = next(item for item in config["stage_a_debug"] if item["task"] == "articulation_points")
        task_name = entry["task"]
        candidate = textwrap.dedent(
            f"""
            def solve(problem):
                from AlgoTuneTasks.factory import TaskFactory
                return TaskFactory({task_name!r}).solve(problem)
            """
        )
        options = {
            "algotune_root": project_root / "external" / "AlgoTune",
            "task_name": task_name,
            "n": entry["n_scales"]["n_3"],
            "seeds": (101, 202, 303),
            "timeout_seconds": 30.0,
            "warmup_runs": 0,
            "timed_runs": 1,
        }
        evaluation = evaluate_candidate(candidate, **options)
        self.assertTrue(evaluation.valid)
        profile = profile_candidate(candidate, **{key: value for key, value in options.items() if key not in {"warmup_runs", "timed_runs"}})
        self.assertTrue(profile.valid)


if __name__ == "__main__":
    unittest.main()

