"""Network communication plot kinds: bandwidth and P2P traffic matrix."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import polars as pl

from cta.analysis import network
from cta.viz import context
from cta.viz import ir
from cta.viz import registry
from cta.viz.kinds import chart_helpers

_BANDWIDTH_CHOICES = ("busbw", "algbw")
_SPLIT_CHOICES = ("label", "api")
_MATRIX_VALUES = ("bytes", "calls", "time_ms")
_BUCKET_ORDER = {
    name: index
    for index, name in enumerate([*network.SIZE_BUCKET_LABELS, "unknown"])
}

_COMMON_OPTIONS = {
    "api": registry.Opt("str", "", "Only this API (nccl, mpi, ucx, p2p)."),
    "op": registry.Opt(
        "str", "", "Only this logical operation (allreduce, ...)."
    ),
    "by": registry.Opt(
        "str",
        "label",
        "One series per group label, or per group label and API.",
        _SPLIT_CHOICES,
    ),
}


def _network_frame(
    ctx: context.DataContext, options: dict[str, Any]
) -> pl.DataFrame:
    """Reads ``network_ops`` with the API and operation filters."""
    ops = ctx.frame("network_ops", options)
    if options["api"]:
        ops = ops.filter(pl.col("api") == options["api"])
    if options["op"]:
        ops = ops.filter(pl.col("op") == options["op"])
    if ops.is_empty():
        raise registry.NotApplicableError("no network calls match api/op")
    return ops


def _series(
    ops: pl.DataFrame, split: str
) -> Iterator[tuple[str, pl.DataFrame]]:
    """Yields (series name, calls): one series per label, or label and API."""
    keys = ["label", "api"] if split == "api" else ["label"]
    for key, rows in ops.group_by(keys, maintain_order=True):
        yield " / ".join(str(part) for part in key), rows


def _per_trial(ops: pl.DataFrame) -> Iterator[pl.DataFrame]:
    """Splits one series' calls by trial."""
    for _, rows in ops.group_by("trial", maintain_order=True):
        yield rows


def _pooled(ops: pl.DataFrame) -> pl.DataFrame:
    """Averages one series over its trials: per API, operation and bucket."""
    trials = ops["trial"].n_unique()
    return (
        pl.concat([network.per_operation(t) for t in _per_trial(ops)])
        .group_by("api", "op", "bucket")
        .agg(pl.exclude("api", "op", "bucket").sum() / trials)
    )


@registry.register_plot(
    "network_bandwidth",
    group="distributed",
    title="Communication bandwidth by operation and size",
    needs="network_ops (nsys MPI/UCX tables, or Kineto NCCL kernels)",
    aliases=("netbw", "comm_bandwidth"),
    options={
        **_COMMON_OPTIONS,
        "metric": registry.Opt(
            "str",
            "busbw",
            "Bus bandwidth (nccl-tests) or algorithm bandwidth.",
            _BANDWIDTH_CHOICES,
        ),
        "top_k": registry.Opt(
            "int", 12, "Most time-consuming operation/size pairs (0 = all)."
        ),
    },
)
def network_bandwidth(
    ctx: context.DataContext, options: dict[str, Any]
) -> ir.Chart:
    """Plots bandwidth per operation and message-size bucket."""
    ops = _network_frame(ctx, options)
    metric = options["metric"]
    column = "weighted_bytes" if metric == "busbw" else "timed_bytes"
    rates: dict[str, dict[str, float]] = {}
    time_by_key: dict[str, float] = {}
    for name, rows in _series(ops, options["by"]):
        pooled = (
            _pooled(rows)
            .group_by("op", "bucket")
            .agg(
                pl.col(column).sum(),
                pl.col("timed_ns").sum(),
                pl.col("duration_ms").sum(),
            )
            .filter(pl.col("timed_ns") > 0, pl.col("bucket") != "unknown")
        )
        for row in pooled.iter_rows(named=True):
            key = f"{row['op']}|{row['bucket']}"
            rates.setdefault(name, {})[key] = row[column] / row["timed_ns"]
            time_by_key[key] = time_by_key.get(key, 0.0) + row["duration_ms"]
    if not rates:
        raise registry.NotApplicableError(
            "no timed network call has a known message size (nsys cannot "
            "size NCCL calls; use a Kineto trace for those)"
        )
    keys = sorted(time_by_key, key=lambda key: -time_by_key[key])
    if options["top_k"] > 0:
        keys = keys[: options["top_k"]]
    keys.sort(
        key=lambda key: (
            key.split("|")[0],
            _BUCKET_ORDER.get(key.split("|")[1], len(_BUCKET_ORDER)),
        )
    )
    traces = [
        ir.Trace(
            "bar",
            x=keys,
            y=[rates[name].get(key, float("nan")) for key in keys],
            name=name,
            style={"ci": index},
            meta={"label": name.split(" / ")[0]},
        )
        for index, name in enumerate(rates)
    ]
    label = "bus bandwidth" if metric == "busbw" else "algorithm bandwidth"
    return chart_helpers.single(
        f"Communication {label}",
        ir.Panel(
            traces=traces,
            xlabel="operation | message size",
            ylabel=f"{label} (GB/s)",
        ),
    )


@registry.register_plot(
    "network_matrix",
    group="distributed",
    title="Point-to-point traffic between ranks",
    needs="network_ops with a known peer (nsys MPI send/recv)",
    aliases=("p2p_matrix", "comm_matrix"),
    options={
        **_COMMON_OPTIONS,
        "value": registry.Opt(
            "str",
            "bytes",
            "What each cell holds per trial: megabytes, calls, or ms.",
            _MATRIX_VALUES,
        ),
    },
)
def network_matrix(
    ctx: context.DataContext, options: dict[str, Any]
) -> ir.Chart:
    """Plots who sends to whom, one heatmap per group label."""
    ops = _network_frame(ctx, options).filter(pl.col("peer") >= 0)
    if ops.is_empty():
        raise registry.NotApplicableError(
            "no call records its peer rank (nsys MPI send/recv do; NCCL "
            "kernels and UCX submits do not)"
        )
    sends = ops.filter(pl.col("op") == "send")
    if sends.is_empty():
        sends = ops.filter(pl.col("op") == "recv").rename(
            {"rank": "peer", "peer": "rank"}
        )
    if sends.is_empty():
        raise registry.NotApplicableError("no point-to-point send or recv call")
    value = options["value"]
    column = {"bytes": "bytes", "calls": "bytes", "time_ms": "duration_ns"}[
        value
    ]
    trials = ops.group_by("label").agg(pl.col("trial").n_unique().alias("n"))
    cells = (
        sends.group_by("label", "rank", "peer")
        .agg(
            pl.col(column).sum().alias("total"),
            pl.len().alias("calls"),
        )
        .join(trials, on="label")
        .with_columns(pl.col("total", "calls") / pl.col("n"))
        .with_columns(
            (
                pl.col("calls") if value == "calls" else pl.col("total") / 1e6
            ).alias("cell")
        )
    )
    ranks = sorted(set(cells["rank"].to_list()) | set(cells["peer"].to_list()))
    index = {rank: position for position, rank in enumerate(ranks)}
    top = max([*cells["cell"].to_list(), 1e-9])
    unit = {"bytes": "MB", "calls": "calls", "time_ms": "ms"}[value]
    panels = []
    for label in chart_helpers.unique_in_order(cells, "label"):
        grid = [[0.0] * len(ranks) for _ in ranks]
        for row in cells.filter(pl.col("label") == label).iter_rows(named=True):
            grid[index[row["rank"]]][index[row["peer"]]] = row["cell"]
        panels.append(
            ir.Panel(
                traces=[
                    ir.Trace(
                        "heatmap",
                        x=ranks,
                        y=ranks,
                        z=grid,
                        style={"cmap": "Blues", "vmin": 0.0, "vmax": top},
                        meta={"label": label},
                    )
                ],
                title=label,
                xlabel="Destination rank",
                ylabel="Source rank",
                colorbar=unit,
                legend=False,
            )
        )
    return chart_helpers.grid("Point-to-point traffic", panels, 2)
