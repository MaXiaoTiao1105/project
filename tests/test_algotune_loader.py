from __future__ import annotations

import textwrap
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

from synergy_opt.algotune_loader import AlgoTuneLoader


@pytest.fixture
def toy_algotune_root(tmp_path: Path) -> Path:
    tasks = tmp_path / "AlgoTuneTasks"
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
            import math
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
    return tmp_path


def test_generate_solve_and_validate_pass(toy_algotune_root: Path) -> None:
    loader = AlgoTuneLoader(toy_algotune_root)
    problem = loader.generate_problem("toy_task", 4, 101)
    assert problem == {"value": 105, "seed": 101}
    assert loader.solve("toy_task", problem) == {"answer": 210}
    assert loader.validate("toy_task", 4, seeds=(101, 202, 303))


def test_numeric_mismatch_is_rejected(toy_algotune_root: Path) -> None:
    loader = AlgoTuneLoader(toy_algotune_root)

    def too_large(problem):
        return {"answer": problem["value"] * 2 + 1}

    report = loader.validate_detailed("toy_task", 4, seeds=(101,), solver=too_large)
    assert not report.valid
    assert report.results[0].error == "official is_solution returned false"


def test_exception_and_nan_are_rejected(toy_algotune_root: Path) -> None:
    loader = AlgoTuneLoader(toy_algotune_root)

    def raises(_problem):
        raise RuntimeError("candidate failed")

    def nan_output(_problem):
        return {"answer": float("nan")}

    assert not loader.validate("toy_task", 4, seeds=(101,), solver=raises)
    nan_report = loader.validate_detailed("toy_task", 4, seeds=(101,), solver=nan_output)
    assert not nan_report.valid
    assert nan_report.results[0].error == "candidate output contains NaN or infinite values"


def test_any_failed_seed_invalidates_run(toy_algotune_root: Path) -> None:
    loader = AlgoTuneLoader(toy_algotune_root)

    def fails_on_202(problem):
        if problem["seed"] == 202:
            return {"answer": -1}
        return {"answer": problem["value"] * 2}

    report = loader.validate_detailed(
        "toy_task", 4, seeds=(101, 202, 303), solver=fails_on_202
    )
    assert not report.valid
    assert [item.valid for item in report.results] == [True, False, True]


def test_official_task_integration_when_available() -> None:
    root = Path(__file__).parents[1] / "external" / "AlgoTune"
    if not root.is_dir():
        pytest.skip("external/AlgoTune is not checked out")
    pytest.importorskip("sympy")
    # The task itself only needs the base class.  Some lightweight benchmark
    # environments omit the optional orjson dependency used by dataset I/O.
    if importlib.util.find_spec("orjson") is None:
        sys.modules["orjson"] = types.SimpleNamespace(
            OPT_APPEND_NEWLINE=0,
            dumps=lambda value, **_: json.dumps(value).encode(),
            loads=lambda value: json.loads(value),
        )
    loader = AlgoTuneLoader(root)
    assert loader.validate("integer_factorization", 1, seeds=(101, 202, 303))

