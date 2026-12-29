"""Deterministic patch ordering, upstream-risk detection, and AST merging."""

from __future__ import annotations

import ast
import copy
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping


CATEGORY_TO_TIER = {
    "data_init": 1,
    "initialization": 1,
    "data_initialization": 1,
    "core_compute": 2,
    "compute": 2,
    "numeric_kernel": 2,
    "algorithmic": 2,
    "algorithmic_simplification": 2,
    "vectorization": 2,
    "cache_reuse": 3,
    "cache": 3,
    "memory_layout": 3,
    "memory_optimization": 3,
    "data_layout": 3,
    "outer_parallel": 4,
    "parallel": 4,
    "threading": 4,
    "multiprocessing": 4,
}


def canonical_tier(category: str) -> int:
    return CATEGORY_TO_TIER.get(category.lower(), 2)


@dataclass
class CandidatePatch:
    patch_id: str
    category: str
    pool_source: str
    source_code: str
    evaluation_results: dict[Any, Any] = field(default_factory=dict)
    profile_result: Any | None = None
    modified_functions: set[str] = field(default_factory=set)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.pool_source not in {"blind", "targeted"}:
            raise ValueError("pool_source must be 'blind' or 'targeted'")
        if not self.patch_id:
            raise ValueError("patch_id must be non-empty")


@dataclass
class MergeResult:
    merged: bool
    source_code: str
    merge_method: str
    conflicts: list[str] = field(default_factory=list)
    ordered_patch_ids: list[str] = field(default_factory=list)

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def to_dict(self) -> dict[str, Any]:
        return {
            "merged": self.merged,
            "source_code": self.source_code,
            "merge_method": self.merge_method,
            "conflicts": list(self.conflicts),
            "ordered_patch_ids": list(self.ordered_patch_ids),
        }


def _score(patch: CandidatePatch) -> float:
    values = patch.evaluation_results
    for key in ("n_full", "full", "100%", 100):
        result = values.get(key)
        if result is not None:
            value = result.get("speedup_score") if isinstance(result, Mapping) else getattr(result, "speedup_score", None)
            if value is not None:
                return float(value)
    for result in reversed(list(values.values())):
        value = result.get("speedup_score") if isinstance(result, Mapping) else getattr(result, "speedup_score", None)
        if value is not None:
            return float(value)
    return float(patch.metadata.get("speedup_score", 0.0))


def _profile_set(profile: Any, name: str) -> set[str]:
    if profile is None:
        return set()
    value = getattr(profile, name, None)
    if value is None and isinstance(profile, Mapping):
        value = profile.get(name)
    return set(value or ())


def _times(value: Any) -> dict[Any, float]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            if isinstance(item, (int, float)):
                result[key] = float(item)
            else:
                timing = item.get("median_seconds") if isinstance(item, Mapping) else getattr(item, "median_seconds", None)
                if timing is not None:
                    result[key] = float(timing)
        return result
    return {}


def is_pending_upstream_patch(
    patch: CandidatePatch,
    baseline_profile: Any | None = None,
    patch_profile: Any | None = None,
    baseline_times: Mapping[Any, float] | None = None,
    patch_times: Mapping[Any, float] | None = None,
) -> bool:
    """Keep correct-but-slow initialization or scaling improvements for pairing."""

    if _score(patch) > 0:
        return False
    patch_profile = patch_profile or patch.profile_result
    baseline_functions = {item.get("function"): item for item in (getattr(baseline_profile, "functions", None) or (baseline_profile or {}).get("functions", []) if isinstance(baseline_profile, Mapping) else ())}
    patch_functions = {item.get("function"): item for item in (getattr(patch_profile, "functions", None) or (patch_profile or {}).get("functions", []) if isinstance(patch_profile, Mapping) else ())}
    new_attrs = _profile_set(patch_profile, "written_attrs") - _profile_set(baseline_profile, "written_attrs")
    init_extra = 0.0
    total_extra = 0.0
    for name, item in patch_functions.items():
        base = baseline_functions.get(name, {})
        base_time = float(base.get("tottime", 0.0)) if isinstance(base, Mapping) else 0.0
        patch_time = float(item.get("tottime", 0.0))
        delta = max(0.0, patch_time - base_time)
        total_extra += delta
        calls = int(item.get("ncalls", 99))
        if calls <= 2 or name == "__init__":
            init_extra += delta
    if new_attrs and total_extra > 0 and init_extra >= 0.5 * total_extra:
        return True
    base = _times(baseline_times)
    current = _times(patch_times or patch.evaluation_results)
    try:
        base_ratio = base["n_10"] / base["n_3"]
        patch_ratio = current["n_10"] / current["n_3"]
    except (KeyError, ZeroDivisionError):
        return False
    return patch_ratio <= 0.90 * base_ratio


def _definitions(tree: ast.Module) -> tuple[dict[str, ast.AST], list[ast.AST]]:
    definitions: dict[str, ast.AST] = {}
    imports: list[ast.AST] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imports.append(node)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            definitions[node.name] = node
    return definitions, imports


def _touched(base_definitions: dict[str, ast.AST], patch_definitions: dict[str, ast.AST]) -> set[tuple[str, str]]:
    touched: set[tuple[str, str]] = set()
    for name, node in patch_definitions.items():
        base_node = base_definitions.get(name)
        if isinstance(node, ast.ClassDef) and name == "Solver":
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    base_methods = {
                        item.name: item
                        for item in (base_node.body if isinstance(base_node, ast.ClassDef) else [])
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                    }
                    if child.name not in base_methods or ast.dump(child, include_attributes=False) != ast.dump(base_methods[child.name], include_attributes=False):
                        touched.add(("method", child.name))
                else:
                    base_items = [
                        item for item in (base_node.body if isinstance(base_node, ast.ClassDef) else [])
                        if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                    ]
                    if not any(ast.dump(child, include_attributes=False) == ast.dump(item, include_attributes=False) for item in base_items):
                        touched.add(("class", name))
        else:
            if base_node is None or ast.dump(node, include_attributes=False) != ast.dump(base_node, include_attributes=False):
                touched.add(("definition", name))
    return touched


def _merge_disjoint(base_source: str, patch_sources: list[str]) -> tuple[str | None, list[str]]:
    base_tree = ast.parse(base_source)
    definitions, imports = _definitions(base_tree)
    base_definitions = copy.deepcopy(definitions)
    occupied: set[tuple[str, str]] = set()
    conflicts: list[str] = []
    merged_imports = list(imports)
    for source in patch_sources:
        tree = ast.parse(source)
        patch_defs, patch_imports = _definitions(tree)
        for item in patch_imports:
            if ast.dump(item) not in {ast.dump(existing) for existing in merged_imports}:
                merged_imports.append(copy.deepcopy(item))
        touched = _touched(base_definitions, patch_defs)
        overlap = occupied & touched
        if overlap:
            conflicts.extend(f"{kind}:{name}" for kind, name in sorted(overlap))
            continue
        occupied |= touched
        for name, node in patch_defs.items():
            if name == "Solver" and isinstance(node, ast.ClassDef) and isinstance(definitions.get(name), ast.ClassDef):
                current = definitions[name]
                assert isinstance(current, ast.ClassDef)
                changed_methods = {method_name for kind, method_name in touched if kind == "method"}
                current_methods = {child.name: child for child in current.body if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))}
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        if child.name not in changed_methods:
                            continue
                        if child.name not in current_methods:
                            current.body.append(copy.deepcopy(child))
                        else:
                            for index, existing in enumerate(current.body):
                                if isinstance(existing, (ast.FunctionDef, ast.AsyncFunctionDef)) and existing.name == child.name:
                                    current.body[index] = copy.deepcopy(child)
                                    break
                    elif ("class", name) in touched:
                        current.body.append(copy.deepcopy(child))
            else:
                if ("definition", name) in touched:
                    definitions[name] = copy.deepcopy(node)
    if conflicts:
        return None, sorted(set(conflicts))
    body: list[ast.AST] = merged_imports + list(definitions.values())
    module = ast.Module(body=body, type_ignores=[])
    ast.fix_missing_locations(module)
    return ast.unparse(module) + "\n", []


def _git_three_way(base_source: str, first: str, second: str) -> str | None:
    with tempfile.TemporaryDirectory(prefix="patch-merge-") as directory:
        root = Path(directory)
        ours, base, theirs = root / "ours.py", root / "base.py", root / "theirs.py"
        ours.write_text(first)
        base.write_text(base_source)
        theirs.write_text(second)
        completed = subprocess.run(["git", "merge-file", "-p", str(ours), str(base), str(theirs)], capture_output=True, text=True)
        if completed.returncode == 0:
            try:
                ast.parse(completed.stdout)
            except SyntaxError:
                return None
            return completed.stdout
    return None


def merge_patches(
    base_source: str,
    patches: list[CandidatePatch],
    llm_resolver: Callable[[str, list[CandidatePatch], str], str] | None = None,
) -> MergeResult:
    ordered = sorted(patches, key=lambda patch: (canonical_tier(patch.category), patch.patch_id))
    ordered_ids = [patch.patch_id for patch in ordered]
    try:
        merged, conflicts = _merge_disjoint(base_source, [patch.source_code for patch in ordered])
    except SyntaxError as exc:
        merged, conflicts = None, [f"syntax:{exc.msg}"]
    if merged is not None:
        return MergeResult(True, merged, "ast_disjoint", ordered_patch_ids=ordered_ids)
    if len(ordered) >= 2:
        current = ordered[0].source_code
        for patch in ordered[1:]:
            current = _git_three_way(base_source, current, patch.source_code)
            if current is None:
                break
        if current is not None:
            return MergeResult(True, current, "git_three_way", ordered_patch_ids=ordered_ids)
    reason = ", ".join(conflicts) or "overlapping definitions"
    if llm_resolver is not None:
        resolved = llm_resolver(base_source, ordered, reason)
        try:
            ast.parse(resolved)
        except SyntaxError as exc:
            return MergeResult(False, base_source, "conflict_unresolved", [f"resolver syntax:{exc.msg}"], ordered_ids)
        return MergeResult(True, resolved, "llm_fusion", conflicts, ordered_ids)
    return MergeResult(False, base_source, "conflict_unresolved", conflicts or [reason], ordered_ids)

