"""Small, dependency-light helpers for loading and checking AlgoTune tasks.

The loader deliberately delegates problem generation, solving, and correctness
checking to the task implementation supplied by AlgoTune.  It only adds path
management, input validation, exception handling for multi-seed checks, and a
guard against non-finite candidate outputs.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import math
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable


class AlgoTuneLoaderError(RuntimeError):
    """Raised when an AlgoTune root or task cannot be loaded."""


@dataclass(frozen=True)
class SeedValidation:
    """Result for one seed in a multi-seed validation run."""

    seed: int
    valid: bool
    error: str | None = None


@dataclass(frozen=True)
class ValidationReport:
    """Detailed result of checking a solver over several seeds."""

    results: tuple[SeedValidation, ...]

    @property
    def valid(self) -> bool:
        return bool(self.results) and all(result.valid for result in self.results)


Solver = Callable[[Any], Any]


def _contains_non_finite(value: Any) -> bool:
    """Return whether a nested result contains a NaN or infinite number."""

    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, complex):
        return not (math.isfinite(value.real) and math.isfinite(value.imag))
    if isinstance(value, dict):
        return any(_contains_non_finite(item) for item in value.values())
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(_contains_non_finite(item) for item in value)
    # Numpy scalars and arrays expose ``tolist`` without making numpy a
    # dependency of this module.
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        try:
            converted = tolist()
        except Exception:
            return False
        if converted is not value:
            return _contains_non_finite(converted)
    return False


class AlgoTuneLoader:
    """Load official AlgoTune tasks from a checked-out repository root."""

    def __init__(self, algotune_root: str | Path):
        self.root = Path(algotune_root).expanduser().resolve()
        self.tasks_root = self.root / "AlgoTuneTasks"
        if not self.tasks_root.is_dir():
            raise AlgoTuneLoaderError(
                f"AlgoTuneTasks directory not found under {self.root}"
            )

    def _activate_root(self) -> None:
        self._install_orjson_fallback()
        root_string = str(self.root)
        if root_string not in sys.path:
            sys.path.insert(0, root_string)
        importlib.invalidate_caches()

        package = sys.modules.get("AlgoTuneTasks")
        package_paths = getattr(package, "__path__", ()) if package else ()
        if package and not any(str(path).startswith(str(self.tasks_root)) for path in package_paths):
            for name in list(sys.modules):
                if name == "AlgoTuneTasks" or name.startswith("AlgoTuneTasks."):
                    del sys.modules[name]

    @staticmethod
    def _install_orjson_fallback() -> None:
        """Provide the small orjson surface needed while importing AlgoTune.

        AlgoTune imports ``orjson`` in its base module even when a caller only
        needs task generation and validation.  Dataset I/O is outside this
        loader, so the standard library is sufficient for that import path.
        """

        if "orjson" in sys.modules:
            return
        try:
            if importlib.util.find_spec("orjson") is not None:
                return
        except (ImportError, ValueError):
            return

        def dumps(value: Any, *args: Any, **kwargs: Any) -> bytes:
            kwargs.pop("option", None)
            kwargs.setdefault("default", lambda item: item.tolist())
            return json.dumps(value, *args, **kwargs).encode("utf-8")

        def loads(value: bytes | str, *args: Any, **kwargs: Any) -> Any:
            if isinstance(value, bytes):
                value = value.decode("utf-8")
            return json.loads(value, *args, **kwargs)

        fallback = types.ModuleType("orjson")
        fallback.dumps = dumps  # type: ignore[attr-defined]
        fallback.loads = loads  # type: ignore[attr-defined]
        for name in (
            "OPT_APPEND_NEWLINE",
            "OPT_INDENT_2",
            "OPT_NAIVE_UTC",
            "OPT_NON_STR_KEYS",
            "OPT_SERIALIZE_NUMPY",
            "OPT_SORT_KEYS",
            "OPT_UTC_Z",
        ):
            setattr(fallback, name, 0)
        sys.modules["orjson"] = fallback

    def load_task(self, task_name: str, **kwargs: Any) -> Any:
        """Instantiate ``task_name`` using AlgoTune's own task factory."""

        if not isinstance(task_name, str) or not task_name.strip():
            raise ValueError("task_name must be a non-empty string")
        if "/" in task_name or "\\" in task_name or task_name.startswith("."):
            raise ValueError("task_name must be a task name, not a path")

        self._activate_root()
        try:
            factory = importlib.import_module("AlgoTuneTasks.factory")
            return factory.TaskFactory(task_name, **kwargs)
        except (ImportError, ModuleNotFoundError, ValueError) as factory_error:
            module_path = self.tasks_root / task_name / f"{task_name}.py"
            if not module_path.is_file():
                raise AlgoTuneLoaderError(
                    f"Could not import AlgoTune task '{task_name}' from {self.root}"
                ) from factory_error
            try:
                importlib.import_module(f"AlgoTuneTasks.{task_name}.{task_name}")
                from AlgoTuneTasks.base import TASK_REGISTRY

                task_class = TASK_REGISTRY.get(task_name)
                if task_class is None:
                    raise AlgoTuneLoaderError(
                        f"Task '{task_name}' did not register with AlgoTune"
                    )
                return task_class(**kwargs)
            except Exception as fallback_exc:
                raise AlgoTuneLoaderError(
                    f"Could not load AlgoTune task '{task_name}': {fallback_exc}"
                ) from fallback_exc

    def generate_problem(self, task: str | Any, n: int, seed: int) -> Any:
        """Generate one problem instance at integer scale ``n`` and ``seed``."""

        task_instance = self.load_task(task) if isinstance(task, str) else task
        _validate_n_and_seed(n, seed)
        return task_instance.generate_problem(n, random_seed=seed)

    def solve(self, task: str | Any, problem: Any, solver: Solver | Any | None = None) -> Any:
        """Call a baseline or candidate solver for one generated problem."""

        task_instance = self.load_task(task) if isinstance(task, str) else task
        solve_fn = _resolve_solver(task_instance, solver)
        return solve_fn(problem)

    def validate_detailed(
        self,
        task: str | Any,
        n: int,
        seeds: Iterable[int] = (101, 202, 303),
        solver: Solver | Any | None = None,
    ) -> ValidationReport:
        """Run official ``is_solution`` validation independently for every seed."""

        seed_values = tuple(seeds)
        if not seed_values:
            raise ValueError("at least one seed is required")
        task_instance = self.load_task(task) if isinstance(task, str) else task
        _validate_n_and_seed(n, seed_values[0])
        solve_fn = _resolve_solver(task_instance, solver)
        results: list[SeedValidation] = []
        for seed in seed_values:
            try:
                _validate_n_and_seed(n, seed)
                problem = task_instance.generate_problem(n, random_seed=seed)
                candidate = solve_fn(problem)
                if _contains_non_finite(candidate):
                    raise ValueError("candidate output contains NaN or infinite values")
                if not bool(task_instance.is_solution(problem, candidate)):
                    raise ValueError("official is_solution returned false")
            except Exception as exc:
                results.append(SeedValidation(int(seed), False, str(exc)))
            else:
                results.append(SeedValidation(int(seed), True))
        return ValidationReport(tuple(results))

    def validate(
        self,
        task: str | Any,
        n: int,
        seeds: Iterable[int] = (101, 202, 303),
        solver: Solver | Any | None = None,
    ) -> bool:
        """Return true only when every requested seed passes ``is_solution``."""

        return self.validate_detailed(task, n, seeds, solver).valid

    validate_seeds = validate


def _resolve_solver(task: Any, solver: Solver | Any | None) -> Solver:
    if solver is None:
        solve_fn = getattr(task, "solve", None)
    elif callable(solver):
        solve_fn = solver
    else:
        solve_fn = getattr(solver, "solve", None)
    if not callable(solve_fn):
        raise TypeError("solver must be callable or expose a callable solve method")
    return solve_fn


def _validate_n_and_seed(n: int, seed: int) -> None:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")


def load_task(algotune_root: str | Path, task_name: str, **kwargs: Any) -> Any:
    """Convenience wrapper around :class:`AlgoTuneLoader.load_task`."""

    return AlgoTuneLoader(algotune_root).load_task(task_name, **kwargs)

