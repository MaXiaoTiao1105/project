from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from synergy_opt.algotune_loader import AlgoTuneLoader, AlgoTuneLoaderError


PROJECT_ROOT = Path(__file__).parents[1]
OFFICIAL_ROOT = PROJECT_ROOT / "external" / "AlgoTune"
HAS_SYMPY = importlib.util.find_spec("sympy") is not None
OFFICIAL_INTEGRATION_AVAILABLE = OFFICIAL_ROOT.is_dir() and HAS_SYMPY


class AlgoTuneLoaderTests(unittest.TestCase):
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
                class Task:
                    pass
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
        self.loader = AlgoTuneLoader(root)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_generate_solve_and_validate_pass(self) -> None:
        problem = self.loader.generate_problem("toy_task", 4, 101)
        self.assertEqual(problem, {"value": 105, "seed": 101})
        self.assertEqual(self.loader.solve("toy_task", problem), {"answer": 210})
        self.assertTrue(self.loader.validate("toy_task", 4, seeds=(101, 202, 303)))

    def test_numeric_mismatch_is_rejected(self) -> None:
        def too_large(problem):
            return {"answer": problem["value"] * 2 + 1}

        report = self.loader.validate_detailed("toy_task", 4, seeds=(101,), solver=too_large)
        self.assertFalse(report.valid)
        self.assertEqual(report.results[0].error, "official is_solution returned false")

    def test_exception_and_nan_are_rejected(self) -> None:
        def raises(_problem):
            raise RuntimeError("candidate failed")

        def nan_output(_problem):
            return {"answer": float("nan")}

        self.assertFalse(self.loader.validate("toy_task", 4, seeds=(101,), solver=raises))
        report = self.loader.validate_detailed("toy_task", 4, seeds=(101,), solver=nan_output)
        self.assertFalse(report.valid)
        self.assertEqual(report.results[0].error, "candidate output contains NaN or infinite values")

    def test_any_failed_seed_invalidates_run(self) -> None:
        def fails_on_202(problem):
            if problem["seed"] == 202:
                return {"answer": -1}
            return {"answer": problem["value"] * 2}

        report = self.loader.validate_detailed(
            "toy_task", 4, seeds=(101, 202, 303), solver=fails_on_202
        )
        self.assertFalse(report.valid)
        self.assertEqual([item.valid for item in report.results], [True, False, True])

    def test_orjson_fallback_is_available_for_imports(self) -> None:
        self.loader.load_task("toy_task")
        fallback_installed = "orjson" in sys.modules and getattr(sys.modules["orjson"], "__spec__", None) is None
        if fallback_installed:
            module = sys.modules["orjson"]
            self.assertIsInstance(module.dumps({"x": 1}), bytes)
            self.assertEqual(module.loads(b'{"x": 1}')["x"], 1)

    def test_missing_dependency_is_preserved_in_error_chain(self) -> None:
        task_dir = self.loader.tasks_root / "broken_task"
        task_dir.mkdir()
        (task_dir / "__init__.py").write_text("")
        (task_dir / "broken_task.py").write_text(
            "import dependency_that_is_not_installed\n"
        )
        with self.assertRaises(AlgoTuneLoaderError) as context:
            self.loader.load_task("broken_task")
        self.assertIn("dependency_that_is_not_installed", str(context.exception))

    def test_task_split_configuration_is_complete(self) -> None:
        config = json.loads(
            (PROJECT_ROOT / "configs" / "protocols" / "task_splits_v1.json").read_text()
        )
        self.assertEqual(len(config["stage_a_debug"]), 3)
        self.assertEqual(len(config["stage_b_stress"]), 12)
        self.assertEqual(len(config["stage_c_general"]), 18)
        groups = list(config.values())
        names = [entry["task"] for group in groups for entry in group]
        self.assertEqual(len(names), len(set(names)))
        for entry in sum(groups, []):
            scales = entry["n_scales"]
            values = [scales[key] for key in ("n_3", "n_10", "n_30", "n_full")]
            self.assertTrue(all(isinstance(value, int) and value > 0 for value in values))
            self.assertEqual(values, sorted(set(values)))
            self.assertTrue(entry["scales_valid"])

    @unittest.skipUnless(
        OFFICIAL_INTEGRATION_AVAILABLE,
        "external/AlgoTune or its integration dependency is unavailable",
    )
    def test_official_task_integration_when_available(self) -> None:
        loader = AlgoTuneLoader(OFFICIAL_ROOT)
        self.assertTrue(loader.validate("integer_factorization", 1, seeds=(101, 202, 303)))


if __name__ == "__main__":
    unittest.main()

