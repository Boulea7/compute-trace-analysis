"""Tests for regression gates: threshold sign, metric direction and groups.

Covers issue #9: negative thresholds that passed regressions, built-in
higher-is-better metrics gated as lower-is-better, and comparisons of
three or more groups whose gates were never checked.
"""

from __future__ import annotations

import ast
import math
import pathlib

import polars as pl
import pytest

from cta import gating
from cta import models
from cta.analysis import stats

_ASPECTS_DIR = (
    pathlib.Path(__file__).resolve().parents[2] / "src" / "cta" / "aspects"
)


def _aspects(frame: pl.DataFrame) -> dict[str, models.AspectResult]:
    """Wraps a summary frame as the results of one aspect named ``lat``."""
    return {"lat": models.AspectResult("lat", "Latency", frame)}


def _pair(metric: str, delta_pct: float | None) -> pl.DataFrame:
    """Builds a pair summary without a direction column."""
    return pl.DataFrame(
        {"metric": [metric], "delta_pct": [delta_pct]},
        schema={"metric": pl.String, "delta_pct": pl.Float64},
    )


def test_issue_reproduction_now_gates_correctly() -> None:
    drop = _aspects(_pair("throughput_per_s", -20.0))
    assert len(gating.evaluate_gates(drop, {"throughput_per_s": -10.0})) == 1
    gain = _aspects(_pair("throughput_per_s", 20.0))
    assert gating.evaluate_gates(gain, {"throughput_per_s": -10.0}) == []

    assert gating._higher_is_better("busbw_GBps|nccl|allreduce|1-16MB")
    assert gating._higher_is_better("comm_overlap_pct")
    assert gating._higher_is_better("gpu_busy_pct")

    summary = stats.compare_scalar_metrics(
        [("mean_step_ms", "ms", True)],
        ["base", "c1", "c2"],
        [
            {"mean_step_ms": [10.0]},
            {"mean_step_ms": [100.0]},
            {"mean_step_ms": [200.0]},
        ],
    )
    latency = {"latency": models.AspectResult("latency", "L", summary)}
    assert gating.missing_gate_metrics(latency, {"mean_step_ms": 5.0}) == []
    violations = gating.evaluate_gates(latency, {"mean_step_ms": 5.0})
    assert [v.candidate for v in violations] == ["c1", "c2"]


@pytest.mark.parametrize("threshold", [-10.0, 10.0])
@pytest.mark.parametrize(
    ("delta_pct", "fails"),
    [(-20.0, True), (-10.0, False), (-5.0, False), (0.0, False), (20.0, False)],
)
def test_threshold_magnitude_is_the_allowed_regression(
    threshold: float, delta_pct: float, fails: bool
) -> None:
    violations = gating.evaluate_gates(
        _aspects(_pair("throughput_per_s", delta_pct)),
        {"throughput_per_s": threshold},
    )
    assert len(violations) == int(fails)
    if fails:
        assert violations[0].observed_pct == pytest.approx(20.0)
        assert violations[0].threshold_pct == threshold
        assert violations[0].candidate is None


@pytest.mark.parametrize(
    ("delta_pct", "fails"),
    [(20.0, True), (5.0, False), (0.0, False), (-20.0, False)],
)
def test_negative_threshold_on_lower_is_better_metric(
    delta_pct: float, fails: bool
) -> None:
    violations = gating.evaluate_gates(
        _aspects(_pair("mean_step_ms", delta_pct)), {"mean_step_ms": -5.0}
    )
    assert len(violations) == int(fails)


def test_zero_threshold_fails_any_regression() -> None:
    gates = {"mean_step_ms": 0.0}
    assert gating.evaluate_gates(_aspects(_pair("mean_step_ms", 0.1)), gates)
    assert not gating.evaluate_gates(
        _aspects(_pair("mean_step_ms", 0.0)), gates
    )


def test_direction_comes_from_the_summary_column() -> None:
    frame = pl.DataFrame(
        {
            "metric": ["custom_score", "throughput_per_s", "latency_ms"],
            "delta_pct": [-20.0, 20.0, -20.0],
            "lower_is_better": [False, True, None],
        }
    )
    gates = {"custom_score": 5.0, "throughput_per_s": 5.0, "latency_ms": 5.0}
    violations = gating.evaluate_gates(_aspects(frame), gates)
    # The column wins over the name; a null value falls back to the name.
    assert [v.metric for v in violations] == [
        "custom_score",
        "throughput_per_s",
    ]


@pytest.mark.parametrize(
    "metric",
    [
        "busbw_GBps|nccl|allreduce|1-16MB",
        "algbw_GBps|nccl|allgather|1-16MB",
        "comm_overlap_pct",
        "gpu_busy_pct",
        "overlapped_comm_ms",
        "sm_active_median_pct",
        "tensor_active_median_pct",
        "sm_issue_median_pct",
        "weighted_sm_pct",
        "weighted_dram_pct",
        "weighted_tensor_pct",
        "weighted_occupancy_pct",
        "overall_arithmetic_intensity",
        "comm_jains_fairness",
        "fused_layer_count",
        "fusion_ratio_pct",
        "low_precision_layer_pct",
        "mean_slack_us",
    ],
)
def test_builtin_higher_is_better_names(metric: str) -> None:
    assert gating._higher_is_better(metric)


@pytest.mark.parametrize(
    "metric", ["stall_mem_pct", "exposed_comm_ms", "latency_ms", "wait_skew_us"]
)
def test_lower_is_better_names(metric: str) -> None:
    assert not gating._higher_is_better(metric)


def _declared_directions() -> dict[str, bool]:
    """Reads every ``(name, unit, lower_is_better)`` the aspects declare.

    Covers the tuple literals passed to ``compare_scalar_metrics`` and the
    ``name: (unit, lower_is_better)`` entries of ``network._UNITS``.
    """
    declared: dict[str, bool] = {}
    for path in sorted(_ASPECTS_DIR.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Tuple) and len(node.elts) == 3:
                values = [getattr(e, "value", None) for e in node.elts]
                if (
                    all(isinstance(e, ast.Constant) for e in node.elts)
                    and isinstance(values[0], str)
                    and isinstance(values[1], str)
                    and isinstance(values[2], bool)
                ):
                    declared[values[0]] = values[2]
            if isinstance(node, ast.Dict):
                for key, value in zip(node.keys, node.values, strict=True):
                    if (
                        isinstance(key, ast.Constant)
                        and isinstance(key.value, str)
                        and isinstance(value, ast.Tuple)
                        and len(value.elts) == 2
                        and isinstance(value.elts[1], ast.Constant)
                        and isinstance(value.elts[1].value, bool)
                    ):
                        declared[key.value] = value.elts[1].value
    return declared


def test_fallback_names_match_declared_directions() -> None:
    declared = _declared_directions()
    # Guards the parser itself: it must find the aspects' metrics.
    assert len(declared) > 50
    assert declared["mean_step_ms"] is True
    assert declared["busbw_GBps"] is False
    wrong = sorted(
        name
        for name, lower_is_better in declared.items()
        if gating._higher_is_better(name) == lower_is_better
    )
    assert wrong == []


@pytest.mark.parametrize("labels", [["a"], ["a", "b"], ["a", "b", "c"]])
def test_compare_scalar_metrics_emits_direction(labels: list[str]) -> None:
    summary = stats.compare_scalar_metrics(
        [("latency_ms", "ms", True), ("throughput_per_s", "1/s", False)],
        labels,
        [{"latency_ms": [1.0], "throughput_per_s": [2.0]} for _ in labels],
    )
    assert summary.columns[-1] == "lower_is_better"
    assert summary.schema["lower_is_better"] == pl.Boolean
    assert summary["lower_is_better"].to_list() == [True, False]


def _three_groups(
    metric: str, lower_is_better: bool, means: list[float]
) -> dict[str, models.AspectResult]:
    """Builds a three-group summary of one metric, one trial per group."""
    summary = stats.compare_scalar_metrics(
        [(metric, "x", lower_is_better)],
        ["base", "c1", "c2"],
        [{metric: [mean]} for mean in means],
    )
    return _aspects(summary)


def test_multi_group_gates_check_every_candidate() -> None:
    aspects = _three_groups("mean_step_ms", True, [10.0, 100.0, 200.0])
    for labels in (["base", "c1", "c2"], None):
        violations = gating.evaluate_gates(
            aspects, {"mean_step_ms": 5.0}, labels
        )
        assert [v.candidate for v in violations] == ["c1", "c2"]
        assert [v.observed_pct for v in violations] == pytest.approx(
            [900.0, 1900.0]
        )
        assert "c1" in violations[0].message
        assert "c2" in violations[1].message


def test_multi_group_higher_is_better_metric() -> None:
    aspects = _three_groups("throughput_per_s", False, [100.0, 50.0, 120.0])
    violations = gating.evaluate_gates(
        aspects, {"throughput_per_s": 10.0}, ["base", "c1", "c2"]
    )
    assert [v.candidate for v in violations] == ["c1"]
    assert violations[0].observed_pct == pytest.approx(50.0)


def test_multi_group_only_failing_candidates() -> None:
    aspects = _three_groups("mean_step_ms", True, [10.0, 10.4, 12.0])
    violations = gating.evaluate_gates(
        aspects, {"mean_step_ms": 5.0}, ["base", "c1", "c2"]
    )
    assert [v.candidate for v in violations] == ["c2"]


def test_pair_violation_names_the_candidate() -> None:
    violations = gating.evaluate_gates(
        _aspects(_pair("mean_step_ms", 20.0)),
        {"mean_step_ms": 5.0},
        ["base", "cand"],
    )
    assert violations[0].candidate == "cand"
    assert "cand" in violations[0].message


@pytest.mark.parametrize("delta_pct", [None, math.nan])
def test_null_or_nan_change_is_unevaluated_not_zero(
    delta_pct: float | None,
) -> None:
    aspects = _aspects(_pair("m", delta_pct))
    assert gating.evaluate_gates(aspects, {"m": 5.0}) == []
    assert gating.unevaluated_gate_metrics(aspects, {"m": 5.0}) == ["m"]


def test_summary_without_change_column() -> None:
    no_change = models.AspectResult(
        "table", "Table", pl.DataFrame({"metric": ["m"], "unit": ["x"]})
    )
    alone = {"table": no_change}
    assert gating.unevaluated_gate_metrics(alone, {"m": 5.0}) == ["m"]
    # Another aspect that checks the metric is enough.
    checked = {"table": no_change, **_aspects(_pair("m", 1.0))}
    assert gating.unevaluated_gate_metrics(checked, {"m": 5.0}) == []


@pytest.mark.parametrize("threshold", ["nan", "inf", "-inf"])
def test_non_finite_threshold_is_rejected(threshold: str) -> None:
    with pytest.raises(ValueError, match="finite"):
        gating.parse_gate_spec(f"m:{threshold}%")
    with pytest.raises(ValueError, match="finite"):
        gating.evaluate_gates(
            _aspects(_pair("m", 1.0)), {"m": float(threshold)}
        )


@pytest.mark.parametrize(
    "labels",
    [
        ["a", "b", "b"],
        ["a", "b", "b_std"],
        ["metric"],
        ["a", "c", "lower_is_better"],
    ],
)
def test_colliding_group_labels_are_rejected(labels: list[str]) -> None:
    with pytest.raises(ValueError, match="ambiguous summary columns"):
        stats.compare_scalar_metrics(
            [("m", "x", True)], labels, [{"m": [1.0]} for _ in labels]
        )


def test_pair_labels_never_collide() -> None:
    summary = stats.compare_scalar_metrics(
        [("m", "x", True)], ["metric", "metric"], [{"m": [1.0]}, {"m": [2.0]}]
    )
    assert summary["delta_pct"].to_list() == pytest.approx([100.0])


# Issue #60: a zero baseline, or a group without values, is not a change.


def _compare(
    trials: list[dict[str, list[float]]],
    lower_is_better: bool = True,
    labels: list[str] | None = None,
) -> dict[str, models.AspectResult]:
    """Compares metric ``m`` across groups with ``compare_scalar_metrics``."""
    labels = labels or ["base", "cand", "c2"][: len(trials)]
    summary = stats.compare_scalar_metrics(
        [("m", "x", lower_is_better)], labels, trials
    )
    return _aspects(summary)


@pytest.mark.parametrize("lower_is_better", [True, False])
@pytest.mark.parametrize(
    ("trials", "reason"),
    [
        ([{"m": [0.0]}, {"m": [50.0]}], "baseline is 0"),
        ([{"m": [10.0]}, {}], "candidate has no values"),
        ([{}, {"m": [10.0]}], "baseline is 0 or has no values"),
    ],
)
def test_undefined_change_is_unchecked_not_passed(
    trials: list[dict[str, list[float]]], reason: str, lower_is_better: bool
) -> None:
    aspects = _compare(trials, lower_is_better)
    row = aspects["lat"].summary.row(0, named=True)
    assert row["delta_pct"] is None
    labels = ["base", "cand"]
    assert gating.evaluate_gates(aspects, {"m": 5.0}, labels) == []
    assert gating.unevaluated_gate_metrics(aspects, {"m": 5.0}, labels) == ["m"]
    (detail,) = gating.unevaluated_gate_details(aspects, {"m": 5.0}, labels)
    assert detail.startswith("'m' (lat, cand): ")
    assert reason in detail


def test_zero_to_zero_is_no_change() -> None:
    aspects = _compare([{"m": [0.0]}, {"m": [0.0]}])
    row = aspects["lat"].summary.row(0, named=True)
    assert row["delta_pct"] == 0.0
    assert row["speedup"] == 1.0
    assert row["delta"] == 0.0
    assert gating.unevaluated_gate_metrics(aspects, {"m": 5.0}) == []
    assert gating.evaluate_gates(aspects, {"m": 5.0}) == []


@pytest.mark.parametrize(
    ("trials", "lower_is_better", "speedup"),
    [
        ([{"m": [10.0]}, {"m": [0.0]}], True, None),
        ([{"m": [0.0]}, {"m": [10.0]}], False, None),
        ([{"m": [0.0]}, {"m": [50.0]}], True, 0.0),
        ([{"m": [10.0]}, {}], True, None),
        ([{"m": [10.0]}, {"m": [5.0]}], True, 2.0),
        ([{"m": [10.0]}, {"m": [5.0]}], False, 0.5),
    ],
)
def test_speedup_is_null_when_undefined(
    trials: list[dict[str, list[float]]],
    lower_is_better: bool,
    speedup: float | None,
) -> None:
    row = _compare(trials, lower_is_better)["lat"].summary.row(0, named=True)
    assert row["speedup"] == (
        None if speedup is None else pytest.approx(speedup)
    )


def test_measured_drop_to_zero_is_still_gated() -> None:
    # A candidate that measured 0 is a real -100%, unlike one with no values.
    aspects = _compare([{"m": [10.0]}, {"m": [0.0]}], lower_is_better=False)
    (violation,) = gating.evaluate_gates(aspects, {"m": 5.0})
    assert violation.observed_pct == pytest.approx(100.0)


def test_three_groups_with_a_candidate_lacking_the_metric() -> None:
    labels = ["base", "c1", "c2"]
    aspects = _compare([{"m": [10.0]}, {}, {"m": [20.0]}], labels=labels)
    row = aspects["lat"].summary.row(0, named=True)
    assert row["base_delta_pct"] == 0.0
    assert row["c1_delta_pct"] is None
    assert row["c2_delta_pct"] == pytest.approx(100.0)
    assert gating.unevaluated_gate_metrics(aspects, {"m": 5.0}, labels) == ["m"]
    assert gating.unevaluated_gate_details(aspects, {"m": 5.0}, labels) == [
        "'m' (lat, c1): the candidate has no values for it"
    ]
    # The other candidate is still gated.
    violations = gating.evaluate_gates(aspects, {"m": 5.0}, labels)
    assert [v.candidate for v in violations] == ["c2"]


def test_three_groups_without_baseline_values() -> None:
    aspects = _compare([{}, {"m": [1.0]}, {"m": [2.0]}], labels=["b", "x", "y"])
    row = aspects["lat"].summary.row(0, named=True)
    assert [row["b_delta_pct"], row["x_delta_pct"], row["y_delta_pct"]] == [
        None,
        None,
        None,
    ]


def test_generic_reasons() -> None:
    assert gating.unevaluated_gate_details(
        _aspects(_pair("m", None)), {"m": 5.0}
    ) == ["'m' (lat): its change is null"]
    assert gating.unevaluated_gate_details(
        _aspects(_pair("m", math.nan)), {"m": 5.0}
    ) == ["'m' (lat): its change is NaN"]
    table = models.AspectResult(
        "table", "Table", pl.DataFrame({"metric": ["m"], "unit": ["x"]})
    )
    assert gating.unevaluated_gate_details({"table": table}, {"m": 5.0}) == [
        "'m' (table): the summary has no change column"
    ]


@pytest.mark.parametrize(
    "trials",
    [
        [{"m": [math.nan]}, {"m": [math.nan]}],
        [{"m": [10.0]}, {"m": [math.nan]}],
        [{"m": [1e-11]}, {"m": [1e300]}],
    ],
)
def test_non_finite_means_give_no_change(
    trials: list[dict[str, list[float]]],
) -> None:
    aspects = _compare(trials)
    row = aspects["lat"].summary.row(0, named=True)
    assert row["delta_pct"] is None
    assert gating.unevaluated_gate_metrics(aspects, {"m": 5.0}) == ["m"]
    if any(math.isnan(group["m"][0]) for group in trials):
        assert row["speedup"] is None


@pytest.mark.parametrize("labels", [["a", "b"], ["a", "b", "c"]])
def test_all_null_changes_keep_a_float_type(labels: list[str]) -> None:
    trials: list[dict[str, list[float]]] = [{"m": [1.0]}] + [
        {} for _ in labels[1:]
    ]
    summary = stats.compare_scalar_metrics([("m", "x", True)], labels, trials)
    change_columns = (
        ["delta", "delta_pct", "speedup"]
        if len(labels) == 2
        else [f"{label}_delta_pct" for label in labels]
    )
    for column in change_columns:
        assert summary.schema[column] == pl.Float64


def test_many_null_changes_before_a_number() -> None:
    metrics = [(f"m{i:03d}", "x", True) for i in range(151)]
    baseline = {name: [0.0] for name, _, _ in metrics}
    candidate = {name: [1.0] for name, _, _ in metrics}
    baseline["m150"] = [2.0]
    summary = stats.compare_scalar_metrics(
        metrics, ["a", "b"], [baseline, candidate]
    )
    assert summary["delta_pct"].null_count() == 150
    assert summary["delta_pct"][-1] == pytest.approx(-50.0)
