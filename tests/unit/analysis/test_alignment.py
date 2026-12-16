"""Tests for op-family alignment in ``cta.analysis.alignment``."""

from __future__ import annotations

import polars as pl

from cta.analysis import alignment


def test_enrich_ops_df_matches_op_family_expr() -> None:
    sample_names = [
        "ncclKernel_AllReduce_RING",
        "ncclAllGather",
        "c10d::reduce_scatter_",
        "all_to_all_v",
        "ncclBroadcast",
        "ncclSend",
        "flash_fwd_kernel",
        "cudnn_conv2d_fprop",
        "ampere_sgemm_128x128",
        "rmsnorm_fwd",
        "softmax_warp_forward",
        "Memcpy HtoD",
        "Memcpy DtoH",
        "Memcpy DtoD",
        "cudaMemsetAsync",
        "embedding_gather",
        "triton_red_fused_sum",
        "vectorized_elementwise_gelu",
        "mystery_custom_op",
    ] * 10
    df = pl.DataFrame({"name": sample_names})
    enriched = alignment.enrich_ops_df(df)
    expected = df.select(alignment.op_family_expr("name").alias("op_family"))[
        "op_family"
    ]
    assert enriched["op_family"].to_list() == expected.to_list()
