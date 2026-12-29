"""Conservative six-filter selection and oracle accounting helpers."""

from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from .patch_merger import CandidatePatch, is_pending_upstream_patch


@dataclass
class FilterResult:
    top_k_ids: list[str]
    champion_id: str | None
    filter_eval_seconds: float
    total_cost_ratio: float
    champion_recall: float
    normalized_speedup_regret: float
    high_gain_false_rejection_rate: float
    queried_scales: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def _get(item: Any, key: str, default: Any = None) -> Any:
    if isinstance(item, Mapping):
        return item.get(key, default)
    return getattr(item, key, default)


def _patches(combo: Any) -> list[CandidatePatch]:
    value = _get(combo, "patches", None)
    return list(value or ())


def _profile(patch: CandidatePatch) -> Any:
    return patch.profile_result


def _score_value(result: Any, default: float = 0.0) -> float:
    value = _get(result, "speedup_score", None)
    if value is None:
        value = _get(result, "g", default)
    return float(value if value is not None else default)


def _wall(result: Any) -> float:
    value = _get(result, "eval_wall_seconds", None)
    if value is None:
        value = _get(result, "metadata", {}).get("eval_wall_seconds", 0.0)
    return float(value or 0.0)


def _probe(combo: Any, scale: str) -> Any:
    probes = _get(combo, "probe_results", {}) or {}
    return probes.get(scale)


def _full(combo: Any) -> Any:
    return _get(combo, "full_result", None) or _probe(combo, "n_full") or _probe(combo, "full")


def _combo_id(combo: Any) -> str:
    return str(_get(combo, "combo_id", _get(combo, "id", "")))


def _single_sum(combo: Any) -> float:
    return sum(_score_value(_get(patch, "evaluation_results", {}).get("n_full") if isinstance(_get(patch, "evaluation_results", {}), Mapping) else None, _get(patch, "metadata", {}).get("speedup_score", 0.0)) for patch in _patches(combo))


def _attr_sets(patch: CandidatePatch) -> tuple[set[str], set[str], set[str]]:
    profile = _profile(patch)
    reads = set(_get(profile, "read_attrs", ()) or ()) | set(_get(profile, "global_reads", ()) or ())
    writes = set(_get(profile, "written_attrs", ()) or ()) | set(_get(profile, "global_writes", ()) or ())
    functions = set(_get(patch, "modified_functions", ()) or ())
    return reads, writes, functions


def has_coupling_or_pending_risk(combo_patches: Iterable[CandidatePatch], baseline_rss_kb: float) -> bool:
    patches = list(combo_patches)
    if any(_get(patch, "metadata", {}).get("speedup_score", _score_value(_get(patch, "evaluation_results", {}).get("n_full") if isinstance(_get(patch, "evaluation_results", {}), Mapping) else None)) <= 0 for patch in patches):
        return True
    all_reads: list[set[str]] = []
    all_writes: list[set[str]] = []
    all_functions: list[set[str]] = []
    parallel = 0
    memory_delta = 0.0
    for patch in patches:
        reads, writes, functions = _attr_sets(patch)
        all_reads.append(reads)
        all_writes.append(writes)
        all_functions.append(functions)
        parallel += int(bool(_get(_profile(patch), "uses_parallel", False)))
        memory_delta += max(0.0, float(_get(patch, "metadata", {}).get("rss_delta_kb", 0.0)))
    for index in range(len(patches)):
        for other in range(index + 1, len(patches)):
            if all_functions[index] & all_functions[other]:
                return True
            if (all_writes[index] & (all_reads[other] | all_writes[other])) or (all_writes[other] & (all_reads[index] | all_writes[index])):
                return True
    return parallel >= 2 or memory_delta >= max(65536.0, 0.5 * float(baseline_rss_kb))


def _linear_extrapolation(combo: Any, scales: list[str]) -> float:
    points = []
    for scale in scales:
        result = _probe(combo, scale)
        n = _get(result, "n", None) or _get(combo, "scale_values", {}).get(scale)
        if result is not None and n and _get(result, "speedup_score", None) is not None:
            points.append((math.log(float(n)), _score_value(result)))
    if not points:
        return _single_sum(combo)
    if len(points) == 1:
        return points[0][1]
    x_mean = statistics.mean(point[0] for point in points)
    y_mean = statistics.mean(point[1] for point in points)
    denominator = sum((point[0] - x_mean) ** 2 for point in points)
    slope = sum((point[0] - x_mean) * (point[1] - y_mean) for point in points) / denominator if denominator else 0.0
    n_full = _get(combo, "n_full", 100)
    return y_mean + slope * (math.log(float(n_full)) - x_mean)


def _slope(combo: Any, first: str = "n_3", second: str = "n_10") -> float:
    a, b = _probe(combo, first), _probe(combo, second)
    if a is None or b is None:
        return 0.0
    na = _get(a, "n", _get(combo, "scale_values", {}).get(first, 3))
    nb = _get(b, "n", _get(combo, "scale_values", {}).get(second, 10))
    if na == nb:
        return 0.0
    return (_score_value(b) - _score_value(a)) / (math.log(float(nb)) - math.log(float(na)))


def _oracle_score(combo: Any) -> float:
    return _score_value(_full(combo), _get(combo, "oracle_speedup", _single_sum(combo)))


def _finalize(combos: list[Any], selected: list[Any], queried: list[str], probe_cost: float = 0.0, oracle_all_combos_full_wall_seconds: float | None = None) -> FilterResult:
    full_runs = [_full(combo) for combo in selected]
    full_cost = sum(_wall(result) for result in full_runs)
    total_cost = probe_cost + full_cost
    oracle = max((_oracle_score(combo) for combo in combos), default=0.0)
    selected_best = max((_oracle_score(combo) for combo in selected), default=0.0)
    champion = max(combos, key=_oracle_score, default=None)
    selected_ids = [_combo_id(combo) for combo in selected]
    champion_recall = 1.0 if champion is not None and _combo_id(champion) in selected_ids else 0.0
    regret = (oracle - selected_best) / oracle if oracle > 0 else 0.0
    high_gain = [combo for combo in combos if _oracle_score(combo) > max(0.0, _single_sum(combo))]
    rejected = sum(_combo_id(combo) not in selected_ids for combo in high_gain)
    false_rejection = rejected / len(high_gain) if high_gain else 0.0
    denominator = oracle_all_combos_full_wall_seconds if oracle_all_combos_full_wall_seconds is not None else sum(_wall(_full(combo)) for combo in combos)
    return FilterResult(selected_ids, _combo_id(champion) if champion else None, total_cost, total_cost / denominator if denominator else 0.0, champion_recall, regret, false_rejection, queried, {"full_retest_count": len(selected)})


def Filter_1_NoInteraction(combos: Iterable[Any], K: int = 1, **kwargs: Any) -> FilterResult:
    values = sorted(list(combos), key=_single_sum, reverse=True)
    return _finalize(values, values[:K], [], 0.0, kwargs.get("oracle_all_combos_full_wall_seconds"))


def Filter_2_Random(combos: Iterable[Any], K: int = 1, random_seed: int = 0, **kwargs: Any) -> FilterResult:
    values = list(combos)
    random.Random(random_seed).shuffle(values)
    return _finalize(values, values[:K], [], 0.0, kwargs.get("oracle_all_combos_full_wall_seconds"))


def Filter_3_Single10(combos: Iterable[Any], K: int = 1, **kwargs: Any) -> FilterResult:
    values = list(combos)
    queried = ["n_10"]
    probe_cost = sum(_wall(_probe(combo, "n_10")) for combo in values)
    ranked = sorted(values, key=lambda combo: _score_value(_probe(combo, "n_10")), reverse=True)
    return _finalize(values, ranked[:K], queried, probe_cost, kwargs.get("oracle_all_combos_full_wall_seconds"))


def Filter_4_ASTSkip_2Scale(combos: Iterable[Any], K: int = 1, baseline_rss_kb: float = 0.0, **kwargs: Any) -> FilterResult:
    values = list(combos)
    queried = []
    probe_cost = 0.0
    estimates = {}
    for combo in values:
        if has_coupling_or_pending_risk(_patches(combo), baseline_rss_kb):
            queried.extend(scale for scale in ("n_3", "n_10") if scale not in queried)
            probe_cost += sum(_wall(_probe(combo, scale)) for scale in ("n_3", "n_10"))
            estimates[_combo_id(combo)] = _linear_extrapolation(combo, ["n_3", "n_10"])
        else:
            estimates[_combo_id(combo)] = _single_sum(combo)
    ranked = sorted(values, key=lambda combo: estimates[_combo_id(combo)], reverse=True)
    return _finalize(values, ranked[:K], queried, probe_cost, kwargs.get("oracle_all_combos_full_wall_seconds"))


def Filter_5_ThreeScaleMean(combos: Iterable[Any], K: int = 1, **kwargs: Any) -> FilterResult:
    values = list(combos)
    minimum = max(K, math.ceil(len(values) / 2))
    first = sorted(values, key=lambda combo: (_score_value(_probe(combo, "n_10")), -_slope(combo)), reverse=True)
    survivors = first[:minimum]
    queried = ["n_3", "n_10"]
    probe_cost = sum(_wall(_probe(combo, scale)) for combo in values for scale in queried)
    queried.append("n_30")
    probe_cost += sum(_wall(_probe(combo, "n_30")) for combo in survivors)
    ranked = sorted(survivors, key=lambda combo: _linear_extrapolation(combo, ["n_3", "n_10", "n_30"]), reverse=True)
    return _finalize(values, ranked[:K], queried, probe_cost, kwargs.get("oracle_all_combos_full_wall_seconds"))


def Filter_6_Ours_Conservative(combos: Iterable[Any], K: int = 1, baseline_rss_kb: float = 0.0, **kwargs: Any) -> FilterResult:
    values = list(combos)
    minimum = max(K, math.ceil(len(values) / 2))
    risky = { _combo_id(combo) for combo in values if has_coupling_or_pending_risk(_patches(combo), baseline_rss_kb) }
    queried = ["n_3", "n_10"]
    probe_cost = sum(_wall(_probe(combo, scale)) for combo in values if _combo_id(combo) in risky for scale in queried)
    protected = [combo for combo in values if _combo_id(combo) in risky or _slope(combo) >= 0]
    protected = sorted(protected, key=lambda combo: _score_value(_probe(combo, "n_10")), reverse=True)
    survivors = protected[:minimum]
    for combo in values:
        if combo not in survivors and len(survivors) < minimum:
            survivors.append(combo)
    queried.append("n_30")
    probe_cost += sum(_wall(_probe(combo, "n_30")) for combo in survivors)
    estimates = {}
    for combo in survivors:
        estimate = _linear_extrapolation(combo, ["n_3", "n_10", "n_30"])
        noise = sum(float(_get(_probe(combo, scale), "log_time_se", 0.0) or 0.0) for scale in ("n_3", "n_10", "n_30"))
        rss = max(0.0, float(_get(_probe(combo, "n_30"), "peak_rss_kb", 0.0) or 0.0) - float(baseline_rss_kb)) / max(1.0, baseline_rss_kb)
        estimates[_combo_id(combo)] = estimate + noise + rss
    ranked = sorted(survivors, key=lambda combo: estimates[_combo_id(combo)], reverse=True)
    if K >= 2:
        low_risk = [combo for combo in values if _combo_id(combo) not in risky and all(_score_value(_get(patch, "evaluation_results", {}).get("n_full") if isinstance(_get(patch, "evaluation_results", {}), Mapping) else None) > 0 for patch in _patches(combo))]
        reserved = max(low_risk, key=_single_sum, default=None)
        if reserved is not None and _combo_id(reserved) not in {_combo_id(combo) for combo in ranked[:K - 1]}:
            ranked = ranked[:K - 1] + [reserved]
    return _finalize(values, ranked[:K], queried, probe_cost, kwargs.get("oracle_all_combos_full_wall_seconds"))


def evaluate_filter_against_oracle(filter_result: FilterResult | str, combos: Iterable[Any] | None = None, *, K: int = 1, oracle_all_combos_full_wall_seconds: float | None = None, **kwargs: Any) -> FilterResult:
    if isinstance(filter_result, FilterResult):
        return filter_result
    if combos is None:
        raise ValueError("combos are required when a filter name is supplied")
    filters = {name: function for name, function in {"Filter_1_NoInteraction": Filter_1_NoInteraction, "Filter_2_Random": Filter_2_Random, "Filter_3_Single10": Filter_3_Single10, "Filter_4_ASTSkip_2Scale": Filter_4_ASTSkip_2Scale, "Filter_5_ThreeScaleMean": Filter_5_ThreeScaleMean, "Filter_6_Ours_Conservative": Filter_6_Ours_Conservative}.items()}
    return filters[filter_result](list(combos), K=K, oracle_all_combos_full_wall_seconds=oracle_all_combos_full_wall_seconds, **kwargs)


def classify_oracle_interactions(records: Iterable[Mapping[str, Any]], alpha: float = 0.05, min_effect: float = math.log(1.05), correction: str = "bh") -> list[dict[str, Any]]:
    rows = []
    for record in records:
        combo_g = float(record.get("combo_g", record.get("g_combo", 0.0)))
        singles = [float(value) for value in record.get("single_g", record.get("singles_g", []))]
        if not singles:
            singles = [float(value) for value in record.get("single_scores", [])]
        effect = combo_g - sum(singles)
        combo_se = float(record.get("combo_se", record.get("se_combo", 0.0)) or 0.0)
        single_se = [float(value) for value in record.get("single_se", [])]
        se = math.sqrt(combo_se * combo_se + sum(value * value for value in single_se))
        z = abs(effect) / se if se else (math.inf if effect else 0.0)
        p_value = math.erfc(z / math.sqrt(2.0)) if math.isfinite(z) else 0.0
        rows.append({"record": record, "combo_g": combo_g, "single_g": singles, "interaction_gain": effect, "se_I": se, "p_value": p_value})
    m = len(rows)
    order = sorted(range(m), key=lambda index: rows[index]["p_value"])
    adjusted = [1.0] * m
    if correction.lower() in {"holm", "holm_bonferroni"}:
        for rank, index in enumerate(order):
            adjusted[index] = min(1.0, (m - rank) * rows[index]["p_value"])
    else:
        running = 1.0
        for rank in range(m - 1, -1, -1):
            index = order[rank]
            running = min(running, rows[index]["p_value"] * m / (rank + 1))
            adjusted[index] = running
    output = []
    for index, row in enumerate(rows):
        significant = adjusted[index] < alpha and abs(row["interaction_gain"]) >= min_effect
        max_single = max([0.0] + row["single_g"])
        if significant and row["interaction_gain"] > 0 and row["combo_g"] > max_single:
            label = "effective_positive_synergy"
        elif significant and row["interaction_gain"] > 0:
            label = "inefficient_synergy"
        elif significant and row["interaction_gain"] < 0:
            label = "negative_conflict"
        else:
            label = "approx_independent"
        output.append({"combo_id": row["record"].get("combo_id", row["record"].get("id")), "interaction_gain": row["interaction_gain"], "se_I": row["se_I"], "p_value": row["p_value"], "p_adj": adjusted[index], "label": label})
    return output

