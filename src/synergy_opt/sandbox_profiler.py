"""Independent candidate evaluation and function-level profiling utilities.

The public functions in this module always execute candidate code in a fresh
Python process.  The parent process only creates a temporary source file,
collects a JSON result, and terminates the process group on timeout.
"""

from __future__ import annotations

import argparse
import ast
import copy
import cProfile
import importlib.util
import json
import math
import os
import pathlib
import pstats
import resource
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import types
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable


DEFAULT_SEEDS = (101, 202, 303)
DEFAULT_THREADS = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def load_candidate_source(source: str | os.PathLike[str]) -> tuple[str, str]:
    """Load candidate source text and return ``(text, display_name)``."""

    if isinstance(source, os.PathLike):
        path = pathlib.Path(source)
        return path.read_text(), str(path)
    if not isinstance(source, str):
        raise TypeError("candidate source must be a string or path")
    possible_path = pathlib.Path(source)
    if "\n" not in source and possible_path.is_file():
        return possible_path.read_text(), str(possible_path)
    return source, "<candidate>"


def log_speedup(baseline_seconds: float, median_seconds: float) -> float:
    """Return ``ln(baseline / candidate)`` with clear input validation."""

    if baseline_seconds <= 0 or median_seconds <= 0:
        raise ValueError("timings must be positive")
    return math.log(baseline_seconds / median_seconds)


@dataclass(frozen=True)
class SeedResult:
    seed: int
    valid: bool
    seconds: float | None = None
    error: str | None = None


@dataclass
class EvaluationResult:
    valid: bool
    status: str
    error: str | None = None
    seed_results: list[SeedResult] = field(default_factory=list)
    timings_seconds: list[float] = field(default_factory=list)
    median_seconds: float | None = None
    log_time_se: float = 0.0
    baseline_seconds: float | None = None
    speedup_score: float | None = None
    peak_rss_kb: int | None = None
    eval_wall_seconds: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["seed_results"] = [asdict(item) for item in self.seed_results]
        return value


@dataclass
class ProfileResult:
    valid: bool
    status: str
    error: str | None = None
    functions: list[dict[str, Any]] = field(default_factory=list)
    call_edges: list[tuple[str, str]] = field(default_factory=list)
    read_attrs: set[str] = field(default_factory=set)
    written_attrs: set[str] = field(default_factory=set)
    global_reads: set[str] = field(default_factory=set)
    global_writes: set[str] = field(default_factory=set)
    uses_parallel: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        for key in ("read_attrs", "written_attrs", "global_reads", "global_writes"):
            result[key] = sorted(result[key])
        return result


def _contains_non_finite(value: Any) -> bool:
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, complex):
        return not (math.isfinite(value.real) and math.isfinite(value.imag))
    if isinstance(value, dict):
        return any(_contains_non_finite(item) for item in value.values())
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(_contains_non_finite(item) for item in value)
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        try:
            converted = tolist()
        except Exception:
            return False
        if converted is not value:
            return _contains_non_finite(converted)
    return False


def _peak_rss_kb() -> int:
    values: list[int] = []
    status = pathlib.Path("/proc/self/status")
    if status.exists():
        for line in status.read_text().splitlines():
            if line.startswith("VmHWM:"):
                values.append(int(line.split()[1]))
                break
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        raw //= 1024
    values.append(int(raw))
    return max(values, default=0)


def _install_orjson_fallback() -> None:
    if "orjson" in sys.modules:
        return
    try:
        if importlib.util.find_spec("orjson") is not None:
            return
    except (ImportError, ValueError):
        return
    module = types.ModuleType("orjson")
    module.dumps = lambda value, *args, **kwargs: json.dumps(value, default=lambda item: item.tolist(), **{key: value for key, value in kwargs.items() if key != "option"}).encode()  # type: ignore[attr-defined]
    module.loads = lambda value, *args, **kwargs: json.loads(value.decode() if isinstance(value, bytes) else value, *args, **kwargs)  # type: ignore[attr-defined]
    for name in ("OPT_APPEND_NEWLINE", "OPT_INDENT_2", "OPT_NAIVE_UTC", "OPT_NON_STR_KEYS", "OPT_SERIALIZE_NUMPY", "OPT_SORT_KEYS", "OPT_UTC_Z"):
        setattr(module, name, 0)
    sys.modules["orjson"] = module


def _load_candidate_definition(path: str) -> tuple[Any, Any | None, Any | None]:
    spec = importlib.util.spec_from_file_location("candidate_module", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not create candidate module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    solver_class = getattr(module, "Solver", None)
    if solver_class is not None:
        return module, solver_class, None
    solve = getattr(module, "solve", None)
    if callable(solve):
        return module, None, solve
    raise TypeError("candidate must define Solver.solve or top-level solve")


def _solve_definition(solver_class: Any | None, solve_function: Any | None, problem: Any) -> Any:
    solver = solver_class() if solver_class is not None else None
    return solver.solve(problem) if solver is not None else solve_function(problem)


def _load_task(root: str, task_name: str) -> Any:
    from synergy_opt.algotune_loader import AlgoTuneLoader

    return AlgoTuneLoader(root).load_task(task_name)


def _candidate_run(
    source_path: str,
    algotune_root: str,
    task_name: str,
    n: int,
    seeds: tuple[int, ...],
    warmup_runs: int,
    timed_runs: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        _, solver_class, solve_function = _load_candidate_definition(source_path)
        task = _load_task(algotune_root, task_name)
    except SyntaxError as exc:
        return {"valid": False, "status": "compile_error", "error": f"{exc.msg} at line {exc.lineno}", "peak_rss_kb": _peak_rss_kb(), "eval_wall_seconds": time.perf_counter() - started}
    except Exception as exc:
        return {"valid": False, "status": "runtime_error", "error": f"{type(exc).__name__}: {exc}", "peak_rss_kb": _peak_rss_kb(), "eval_wall_seconds": time.perf_counter() - started}

    seed_results = []
    for seed in seeds:
        try:
            problem = task.generate_problem(n, random_seed=seed)
            try:
                output = _solve_definition(solver_class, solve_function, problem)
            except Exception as exc:
                return {"valid": False, "status": "runtime_error", "error": f"seed {seed}: {type(exc).__name__}: {exc}", "seed_results": seed_results, "peak_rss_kb": _peak_rss_kb(), "eval_wall_seconds": time.perf_counter() - started}
            if _contains_non_finite(output):
                raise ValueError("candidate output contains NaN or infinite values")
            if not bool(task.is_solution(problem, output)):
                raise ValueError("official is_solution returned false")
        except Exception as exc:
            seed_results.append({"seed": seed, "valid": False, "seconds": None, "error": str(exc)})
            return {"valid": False, "status": "validation_failed", "error": f"seed {seed}: {exc}", "seed_results": seed_results, "peak_rss_kb": _peak_rss_kb(), "eval_wall_seconds": time.perf_counter() - started}
        seed_results.append({"seed": seed, "valid": True, "seconds": None})

    timing_problem = task.generate_problem(n, random_seed=seeds[0])
    for _ in range(warmup_runs):
        problem_input = copy.deepcopy(timing_problem)
        _solve_definition(solver_class, solve_function, problem_input)
    timings = []
    for _ in range(timed_runs):
        problem_input = copy.deepcopy(timing_problem)
        begin = time.perf_counter()
        _solve_definition(solver_class, solve_function, problem_input)
        timings.append(time.perf_counter() - begin)
    return {
        "valid": True,
        "status": "ok",
        "seed_results": seed_results,
        "timings_seconds": timings,
        "eval_wall_seconds": time.perf_counter() - started,
        "peak_rss_kb": _peak_rss_kb(),
    }


def _profile_run(source_path: str, algotune_root: str, task_name: str, n: int, seeds: tuple[int, ...]) -> dict[str, Any]:
    try:
        source_text = pathlib.Path(source_path).read_text()
        static = _static_dependencies(source_text)
        _, solver_class, solve_function = _load_candidate_definition(source_path)
        task = _load_task(algotune_root, task_name)
    except SyntaxError as exc:
        return {"valid": False, "status": "compile_error", "error": f"{exc.msg} at line {exc.lineno}"}
    except Exception as exc:
        return {"valid": False, "status": "runtime_error", "error": f"{type(exc).__name__}: {exc}"}

    edges: set[tuple[str, str]] = set()
    previous: list[tuple[str, str]] = []

    def trace(frame: Any, event: str, arg: Any) -> Any:
        if event == "call":
            callee = (str(frame.f_code.co_filename), frame.f_code.co_name)
            if previous and (previous[-1][0] == source_path or callee[0] == source_path):
                edges.add((previous[-1][1], callee[1]))
            previous.append(callee)
        elif event == "return" and previous:
            previous.pop()
        return trace

    seed_results = []
    for seed in seeds:
        problem = task.generate_problem(n, random_seed=seed)
        sys.setprofile(trace)
        try:
            output = _solve_definition(solver_class, solve_function, problem)
        except Exception as exc:
            return {"valid": False, "status": "runtime_error", "error": f"{type(exc).__name__}: {exc}", "static": static, "call_edges": sorted(edges)}
        finally:
            sys.setprofile(None)
        if _contains_non_finite(output) or not bool(task.is_solution(problem, output)):
            seed_results.append({"seed": seed, "valid": False})
            return {"valid": False, "status": "validation_failed", "error": f"seed {seed}: official is_solution returned false", "static": static, "call_edges": sorted(edges), "seed_results": seed_results}
        seed_results.append({"seed": seed, "valid": True})

    profiler = cProfile.Profile()
    for seed in seeds:
        problem = task.generate_problem(n, random_seed=seed)
        profiler.enable()
        try:
            _solve_definition(solver_class, solve_function, problem)
        finally:
            profiler.disable()
    stats = pstats.Stats(profiler)
    total_tottime = sum(value[2] for key, value in stats.stats.items() if str(key[0]) == source_path)
    functions = []
    for key, value in stats.stats.items():
        filename, line, function = key
        if str(filename) != source_path:
            continue
        primitive_calls, calls, tottime, cumtime, _ = value
        functions.append({"function": function, "line": line, "ncalls": calls, "tottime": tottime, "cumtime": cumtime, "tottime_share": tottime / total_tottime if total_tottime else 0.0})
    return {"valid": True, "status": "ok", "functions": functions, "call_edges": sorted(edges), "static": static, "seed_results": seed_results, "peak_rss_kb": _peak_rss_kb()}


def _static_dependencies(source: str) -> dict[str, Any]:
    tree = ast.parse(source)
    functions = []
    read_attrs: set[str] = set()
    written_attrs: set[str] = set()
    global_reads: set[str] = set()
    global_writes: set[str] = set()
    uses_parallel = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append(node.name)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
            target = written_attrs if isinstance(node.ctx, ast.Store) else read_attrs
            target.add(node.attr)
        if isinstance(node, ast.Import):
            uses_parallel = uses_parallel or any(alias.name.split(".")[0] in {"multiprocessing", "joblib", "concurrent"} for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            uses_parallel = uses_parallel or (node.module or "").split(".")[0] in {"multiprocessing", "joblib", "concurrent"}
    module_nodes = [node for node in tree.body if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    for node in module_nodes:
        for child in ast.walk(node):
            if isinstance(child, ast.Name):
                (global_reads if isinstance(child.ctx, ast.Load) else global_writes).add(child.id)
    return {"functions": sorted(set(functions)), "read_attrs": sorted(read_attrs), "written_attrs": sorted(written_attrs), "global_reads": sorted(global_reads), "global_writes": sorted(global_writes), "uses_parallel": uses_parallel}


def _run_process(mode: str, source_text: str, algotune_root: str, task_name: str, n: int, seeds: tuple[int, ...], timeout_seconds: float, cpu_cores: Iterable[int] | None, thread_env: dict[str, str], warmup_runs: int = 0, timed_runs: int = 0) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="sandbox-profiler-") as temporary:
        source_path = pathlib.Path(temporary) / "candidate.py"
        output_path = pathlib.Path(temporary) / "result.json"
        source_path.write_text(source_text)
        runner = [sys.executable, "-m", "synergy_opt.sandbox_profiler", "--worker", mode, str(source_path), algotune_root, task_name, str(n), ",".join(map(str, seeds)), str(warmup_runs), str(timed_runs), str(output_path)]
        command = runner
        taskset_applied = False
        if cpu_cores and sys.platform.startswith("linux") and pathlib.Path("/usr/bin/taskset").exists():
            command = ["taskset", "-c", ",".join(map(str, cpu_cores))] + runner
            taskset_applied = True
        environment = os.environ.copy()
        environment.update(thread_env)
        source_root = str(pathlib.Path(__file__).resolve().parents[1])
        existing_pythonpath = environment.get("PYTHONPATH")
        environment["PYTHONPATH"] = source_root if not existing_pythonpath else f"{source_root}{os.pathsep}{existing_pythonpath}"
        process = subprocess.Popen(command, env=environment, start_new_session=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            _, stderr = process.communicate(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            return {"valid": False, "status": "timeout", "error": f"exceeded {timeout_seconds}s", "metadata": {"taskset_applied": taskset_applied}}
        if not output_path.exists():
            return {"valid": False, "status": "runtime_error", "error": stderr[-800:] or f"child exited {process.returncode}", "metadata": {"taskset_applied": taskset_applied}}
        result = json.loads(output_path.read_text())
        result.setdefault("metadata", {})["taskset_applied"] = taskset_applied
        return result


def evaluate_candidate(candidate_source: str | os.PathLike[str], *, algotune_root: str | os.PathLike[str], task_name: str, n: int, seeds: tuple[int, ...] = DEFAULT_SEEDS, timeout_seconds: float = 30.0, warmup_runs: int = 2, timed_runs: int = 7, cpu_cores: Iterable[int] | None = None, thread_env: dict[str, str] | None = None, baseline_seconds: float | None = None) -> EvaluationResult:
    """Evaluate one candidate in one fresh child process.

    The child validates every seed once, then reuses a pre-generated timing
    problem for warmups and formal timings.  A separate call to this function
    always creates a separate child process.
    """

    source_text, display_name = load_candidate_source(candidate_source)
    if not seeds:
        raise ValueError("at least one seed is required")
    if warmup_runs < 0 or timed_runs < 1:
        raise ValueError("warmup_runs must be non-negative and timed_runs positive")
    environment = dict(DEFAULT_THREADS)
    if thread_env:
        environment.update({key: str(value) for key, value in thread_env.items()})
    run = _run_process("evaluate", source_text, str(algotune_root), task_name, n, tuple(seeds), timeout_seconds, cpu_cores, environment, warmup_runs, timed_runs)
    metadata = {"candidate": display_name, "thread_env": environment, "cpu_cores": list(cpu_cores or ()), **run.get("metadata", {})}
    if not run.get("valid"):
        seed_results = [SeedResult(**item) for item in run.get("seed_results", [])]
        return EvaluationResult(False, run["status"], run.get("error"), seed_results=seed_results, peak_rss_kb=run.get("peak_rss_kb"), eval_wall_seconds=run.get("eval_wall_seconds"), metadata=metadata)
    timings = [float(value) for value in run["timings_seconds"]]
    median = statistics.median(timings)
    log_values = [math.log(value) for value in timings]
    log_se = statistics.stdev(log_values) / math.sqrt(len(log_values)) if len(log_values) > 1 else 0.0
    score = log_speedup(baseline_seconds, median) if baseline_seconds is not None else None
    return EvaluationResult(True, "ok", seed_results=[SeedResult(**item) for item in run["seed_results"]], timings_seconds=timings, median_seconds=median, log_time_se=log_se, baseline_seconds=baseline_seconds, speedup_score=score, peak_rss_kb=int(run.get("peak_rss_kb", 0)), eval_wall_seconds=float(run["eval_wall_seconds"]), metadata=metadata)


def profile_candidate(candidate_source: str | os.PathLike[str], *, algotune_root: str | os.PathLike[str], task_name: str, n: int, seeds: tuple[int, ...] = DEFAULT_SEEDS, timeout_seconds: float = 30.0, cpu_cores: Iterable[int] | None = None, thread_env: dict[str, str] | None = None) -> ProfileResult:
    """Profile candidate functions and return static and dynamic dependencies."""

    source_text, display_name = load_candidate_source(candidate_source)
    environment = dict(DEFAULT_THREADS)
    if thread_env:
        environment.update({key: str(value) for key, value in thread_env.items()})
    result = _run_process("profile", source_text, str(algotune_root), task_name, n, tuple(seeds), timeout_seconds, cpu_cores, environment)
    if not result.get("valid"):
        return ProfileResult(False, result["status"], result.get("error"), metadata={"candidate": display_name, **result.get("metadata", {})})
    static = result.get("static", {})
    return ProfileResult(True, "ok", functions=result.get("functions", []), call_edges=[tuple(edge) for edge in result.get("call_edges", [])], read_attrs=set(static.get("read_attrs", [])), written_attrs=set(static.get("written_attrs", [])), global_reads=set(static.get("global_reads", [])), global_writes=set(static.get("global_writes", [])), uses_parallel=bool(static.get("uses_parallel", False)), metadata={"candidate": display_name, "thread_env": environment, "cpu_cores": list(cpu_cores or ()), "taskset_applied": result.get("metadata", {}).get("taskset_applied", False)})


def _worker_main(mode: str, source_path: str, algotune_root: str, task_name: str, n: int, seeds: tuple[int, ...], warmup_runs: int, timed_runs: int, output_path: str) -> int:
    _install_orjson_fallback()
    sys.path.insert(0, str(pathlib.Path.cwd() / "src"))
    result = _candidate_run(source_path, algotune_root, task_name, n, seeds, warmup_runs, timed_runs) if mode == "evaluate" else _profile_run(source_path, algotune_root, task_name, n, seeds)
    pathlib.Path(output_path).write_text(json.dumps(result))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", nargs=9)
    args = parser.parse_args()
    if args.worker:
        mode, source, root, task, n, seeds, warmup_runs, timed_runs, output = args.worker
        return _worker_main(mode, source, root, task, int(n), tuple(int(seed) for seed in seeds.split(",") if seed), int(warmup_runs), int(timed_runs), output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

