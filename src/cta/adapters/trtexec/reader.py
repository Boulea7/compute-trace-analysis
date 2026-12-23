"""TensorRT trtexec timing, layer profile, and engine layer-info JSON adapters.

Three ``trtexec`` exports are read, each by its own adapter: per-query timings
(``--exportTimes``), per-layer profiles (``--exportProfile``) and engine layer
information (``--exportLayerInfo``).
"""

from __future__ import annotations

import pathlib
from typing import Any

import orjson
import polars as pl

from cta import models
from cta import plugins
from cta import table_schemas
from cta.adapters import common
from cta.analysis import alignment

TRT_PROFILE_SCHEMA = pl.Schema(
    {
        "name": pl.String(),
        "op_family": pl.String(),
        "avg_ms": pl.Float64(),
        "median_ms": pl.Float64(),
        "time_share_pct": pl.Float64(),
        "is_fused": pl.Boolean(),
    }
)

TRT_ENGINE_SCHEMA = pl.Schema(
    {
        "name": pl.String(),
        "layer_type": pl.String(),
        "precision": pl.String(),
        "tactic": pl.String(),
        "is_fused": pl.Boolean(),
    }
)


def _is_fused_layer_name(name: str) -> bool:
    """Returns whether a TensorRT layer name denotes several fused layers."""
    return (
        "+" in name
        or "||" in name
        or "fused" in name.lower()
        or "myelin" in name.lower()
    )


def _ms_to_ns(value_ms: Any) -> int:
    """Converts a trtexec millisecond value to integer nanoseconds."""
    return int(round(float(value_ms) * 1e6))


def _optional_ms_to_ns(
    record: dict[str, Any], key: str, default_ns: int
) -> int:
    """Returns ``record[key]`` in nanoseconds, or ``default_ns`` if unset."""
    if record.get(key) is not None:
        return _ms_to_ns(record[key])
    return default_ns


def _query_event_row(
    step_id: int,
    name: str,
    category: str,
    start_ns: int,
    end_ns: int,
    stream: int,
) -> dict[str, object]:
    """Builds the kernels row of one query phase (H2D, compute or D2H)."""
    return {
        "step": step_id,
        "scope": "trtexec_query",
        "name": name,
        "category": category,
        "start_ns": start_ns,
        "end_ns": end_ns,
        "duration_ns": end_ns - start_ns,
        "bytes": 0,
        "stream": stream,
    }


@plugins.register_adapter("trtexec_timing", version="1.1")
class TrtTimingAdapter:
    """Reads ``trtexec --exportTimes`` JSON: one step per inference query.

    Each query becomes a step spanning its host-to-device copy, compute and
    device-to-host copy; each non-empty phase becomes one kernels-table row.

    Attributes:
        format_name: The registered format name, ``"trtexec_timing"``.
        version: The adapter version, part of the ingest cache key.
    """

    format_name = "trtexec_timing"
    version = "1.1"

    def detect(self, path: pathlib.Path) -> bool:
        """Returns whether a file looks like a trtexec timing export.

        Args:
            path: The candidate file.

        Returns:
            True for a ``.json`` file whose head mentions both
            ``startComputeMs`` and ``endComputeMs``.
        """
        if path.suffix.lower() != ".json":
            return False
        head = common.peek_text(path)
        return "startComputeMs" in head and "endComputeMs" in head

    def ingest(
        self, artifact: models.TraceArtifact, out_dir: pathlib.Path
    ) -> dict[str, pathlib.Path]:
        """Converts the timing exports of an artifact to steps and kernels.

        Queries are numbered across all files in sorted path order. Queries
        missing either compute timestamp or without a positive overall span
        are skipped. A missing H2D (D2H) start defaults to the compute start
        (end), and a missing copy end to that copy's start.

        Args:
            artifact: The artifact whose JSON files are read.
            out_dir: The directory the Parquet tables are written to.

        Returns:
            The paths of the ``steps`` and ``kernels`` Parquet tables, by
            table name.
        """
        step_rows: list[dict[str, object]] = []
        kernel_rows: list[dict[str, object]] = []
        step_id = 0

        for path in sorted(artifact.paths):
            records = orjson.loads(path.read_bytes())
            if not isinstance(records, list):
                continue
            for record in records:
                if (
                    not isinstance(record, dict)
                    or record.get("startComputeMs") is None
                    or record.get("endComputeMs") is None
                ):
                    continue
                compute_start_ns = _ms_to_ns(record["startComputeMs"])
                compute_end_ns = _ms_to_ns(record["endComputeMs"])
                h2d_start_ns = _optional_ms_to_ns(
                    record, "startH2dMs", compute_start_ns
                )
                h2d_end_ns = _optional_ms_to_ns(
                    record, "endH2dMs", h2d_start_ns
                )
                d2h_start_ns = _optional_ms_to_ns(
                    record, "startD2hMs", compute_end_ns
                )
                d2h_end_ns = _optional_ms_to_ns(
                    record, "endD2hMs", d2h_start_ns
                )

                query_start_ns = min(
                    h2d_start_ns, compute_start_ns, d2h_start_ns
                )
                query_end_ns = max(h2d_end_ns, compute_end_ns, d2h_end_ns)
                if query_end_ns <= query_start_ns:
                    continue

                step_rows.append(
                    {
                        "step": step_id,
                        "start_ns": query_start_ns,
                        "end_ns": query_end_ns,
                        "duration_ns": query_end_ns - query_start_ns,
                    }
                )
                if h2d_end_ns > h2d_start_ns:
                    kernel_rows.append(
                        _query_event_row(
                            step_id,
                            "Memcpy_H2D",
                            "memcpy",
                            h2d_start_ns,
                            h2d_end_ns,
                            stream=1,
                        )
                    )
                if compute_end_ns > compute_start_ns:
                    kernel_rows.append(
                        _query_event_row(
                            step_id,
                            "trt_compute",
                            "compute",
                            compute_start_ns,
                            compute_end_ns,
                            stream=0,
                        )
                    )
                if d2h_end_ns > d2h_start_ns:
                    kernel_rows.append(
                        _query_event_row(
                            step_id,
                            "Memcpy_D2H",
                            "memcpy",
                            d2h_start_ns,
                            d2h_end_ns,
                            stream=1,
                        )
                    )
                step_id += 1

        if step_rows:
            steps = table_schemas.conform(
                pl.DataFrame(step_rows), table_schemas.STEPS
            )
        else:
            steps = pl.DataFrame(schema=table_schemas.STEPS)
        if kernel_rows:
            kernels = table_schemas.conform(
                alignment.enrich_ops_df(pl.DataFrame(kernel_rows), "name"),
                table_schemas.KERNELS,
            )
        else:
            kernels = pl.DataFrame(schema=table_schemas.KERNELS)

        return common.write_tables(
            out_dir, {"steps": steps, "kernels": kernels}
        )


@plugins.register_adapter("trtexec_profile", version="1.3")
class TrtLayerProfileAdapter:
    """Reads ``trtexec --exportProfile`` JSON: per-layer timing statistics.

    Attributes:
        format_name: The registered format name, ``"trtexec_profile"``.
        version: The adapter version, part of the ingest cache key.
    """

    format_name = "trtexec_profile"
    version = "1.3"

    def detect(self, path: pathlib.Path) -> bool:
        """Returns whether a file looks like a trtexec layer profile.

        Args:
            path: The candidate file.

        Returns:
            True for a ``.json`` file whose head mentions ``percentage`` and
            either ``averageMs`` or ``timeMs``.
        """
        if path.suffix.lower() != ".json":
            return False
        head = common.peek_text(path)
        return (
            "averageMs" in head or "timeMs" in head
        ) and "percentage" in head

    def ingest(
        self, artifact: models.TraceArtifact, out_dir: pathlib.Path
    ) -> dict[str, pathlib.Path]:
        """Converts the layer profiles of an artifact to one layer table.

        Entries without a ``name`` (such as the leading ``count`` record)
        are skipped. The average falls back to total ``timeMs`` divided by
        the file's positive run count, or null if either is unavailable.
        The median falls back to the average.

        Args:
            artifact: The artifact whose JSON files are read.
            out_dir: The directory the Parquet table is written to.

        Returns:
            The path of the ``trt_profile`` Parquet table, by table name.
        """
        layer_rows: list[dict[str, object]] = []
        for path in sorted(artifact.paths):
            records = orjson.loads(path.read_bytes())
            if not isinstance(records, list):
                continue
            count = (
                records[0].get("count")
                if records and isinstance(records[0], dict)
                else None
            )
            if (
                not isinstance(count, int)
                or isinstance(count, bool)
                or count <= 0
            ):
                count = None
            for record in records:
                if not isinstance(record, dict) or "name" not in record:
                    continue
                name = str(record["name"])
                average = record.get("averageMs")
                total = record.get("timeMs")
                avg_ms: float | None = None
                if average is not None and average != "":
                    avg_ms = float(average)
                elif count is not None and total is not None and total != "":
                    avg_ms = float(total) / count
                median = record.get("medianMs")
                median_ms = (
                    avg_ms if median is None or median == "" else float(median)
                )
                time_share_pct = float(record.get("percentage", 0.0) or 0.0)
                layer_rows.append(
                    {
                        "name": name,
                        "avg_ms": avg_ms,
                        "median_ms": median_ms,
                        "time_share_pct": time_share_pct,
                        "is_fused": _is_fused_layer_name(name),
                    }
                )

        if layer_rows:
            layers = (
                alignment.enrich_ops_df(
                    pl.DataFrame(layer_rows, infer_schema_length=None), "name"
                )
                .select(
                    "name",
                    "op_family",
                    "avg_ms",
                    "median_ms",
                    "time_share_pct",
                    "is_fused",
                )
                .cast(TRT_PROFILE_SCHEMA)
            )
        else:
            layers = pl.DataFrame(schema=TRT_PROFILE_SCHEMA)

        return common.write_tables(out_dir, {"trt_profile": layers})


def _extract_trt_precision(layer: dict[str, Any]) -> str:
    """Returns a layer's precision as INT8, FP8, FP16, BF16, FP32 or raw text.

    The precision comes from ``Precision`` or ``ParameterType``, else from the
    data type of the first input (then output) port. Unrecognised values are
    returned upper-cased, and a missing value as ``"UNKNOWN"``.
    """
    raw_precision = str(
        layer.get("Precision") or layer.get("ParameterType") or ""
    ).upper()
    if not raw_precision:
        for port_key in ("Inputs", "Outputs"):
            ports = layer.get(port_key)
            if isinstance(ports, list) and ports and isinstance(ports[0], dict):
                first_port = ports[0]
                raw_precision = str(
                    first_port.get("Format/Datatype")
                    or first_port.get("Datatype")
                    or ""
                ).upper()
                if raw_precision:
                    break
    if "INT8" in raw_precision:
        return "INT8"
    if "FP8" in raw_precision:
        return "FP8"
    if "HALF" in raw_precision or "FP16" in raw_precision:
        return "FP16"
    if "BF16" in raw_precision or "BFLOAT16" in raw_precision:
        return "BF16"
    if "FLOAT" in raw_precision or "FP32" in raw_precision:
        return "FP32"
    return raw_precision or "UNKNOWN"


@plugins.register_adapter("trtexec_engine", version="1.1")
class TrtEngineInfoAdapter:
    """Reads ``trtexec --exportLayerInfo`` JSON: the engine's layer list.

    Attributes:
        format_name: The registered format name, ``"trtexec_engine"``.
        version: The adapter version, part of the ingest cache key.
    """

    format_name = "trtexec_engine"
    version = "1.1"

    def detect(self, path: pathlib.Path) -> bool:
        """Returns whether a file looks like a trtexec engine layer-info export.

        Args:
            path: The candidate file.

        Returns:
            True for a ``.json`` file whose head has a ``"Layers"`` key and a
            ``"LayerType"``, ``"TacticValue"`` or ``"ParameterType"`` key.
        """
        if path.suffix.lower() != ".json":
            return False
        head = common.peek_text(path)
        return '"Layers"' in head and (
            '"LayerType"' in head
            or '"TacticValue"' in head
            or '"ParameterType"' in head
        )

    def ingest(
        self, artifact: models.TraceArtifact, out_dir: pathlib.Path
    ) -> dict[str, pathlib.Path]:
        """Converts the engine layer lists of an artifact to one layer table.

        Layers given only by name get an ``"Unknown"`` type and
        ``"UNKNOWN"`` precision.

        Args:
            artifact: The artifact whose JSON files are read.
            out_dir: The directory the Parquet table is written to.

        Returns:
            The path of the ``trt_engine`` Parquet table, by table name.
        """
        layer_rows: list[dict[str, object]] = []
        for path in sorted(artifact.paths):
            engine_info = orjson.loads(path.read_bytes())
            layer_entries = (
                engine_info.get("Layers", [])
                if isinstance(engine_info, dict)
                else []
            )
            for layer in layer_entries:
                if isinstance(layer, str):
                    layer_rows.append(
                        {
                            "name": layer,
                            "layer_type": "Unknown",
                            "precision": "UNKNOWN",
                            "tactic": "",
                            "is_fused": _is_fused_layer_name(layer),
                        }
                    )
                elif isinstance(layer, dict):
                    name = str(layer.get("Name") or "")
                    layer_type = str(
                        layer.get("LayerType")
                        or layer.get("ParameterType")
                        or "Unknown"
                    )
                    tactic = layer.get("TacticName") or layer.get("TacticValue")
                    layer_rows.append(
                        {
                            "name": name,
                            "layer_type": layer_type,
                            "precision": _extract_trt_precision(layer),
                            "tactic": "" if tactic is None else str(tactic),
                            "is_fused": _is_fused_layer_name(name),
                        }
                    )

        layers = pl.DataFrame(layer_rows, schema=TRT_ENGINE_SCHEMA)
        return common.write_tables(out_dir, {"trt_engine": layers})
