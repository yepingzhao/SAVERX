from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_saverx_denoise_overview import (
    build_overview,
    build_summary,
    compute_supervised_metrics,
)


def test_compute_supervised_metrics_row_l1() -> None:
    inp = sp.csr_matrix(np.array([[2.0, 0.0], [0.0, 4.0], [0.0, 0.0]]))
    den = sp.csr_matrix(np.array([[0.0, 0.0], [0.0, 4.0], [0.0, 1.0]]))
    tgt = sp.csr_matrix(np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]))
    m = compute_supervised_metrics(inp, den, tgt)
    assert np.allclose(m["input_crosstalk_mae"], [1.0, 2.0, 0.0])
    assert np.allclose(m["remaining_crosstalk_mae"], [0.0, 2.0, 0.5])
    assert np.allclose(m["removed_crosstalk_mae"], [1.0, 0.0, -0.5])
    assert np.allclose(m["denoise_improvement_rate"], [1.0, 0.0, 0.0])
    assert m["denoise_is_improved"].tolist() == [True, False, False]


def test_build_summary_has_fixed_columns_and_bool_to_int() -> None:
    detail = pd.DataFrame(
        {
            "input_crosstalk_mae": [1.0, 3.0, 5.0],
            "denoise_is_improved": [True, False, True],
        }
    )
    summary = build_summary(detail, ["input_crosstalk_mae", "denoise_is_improved"])
    assert list(summary.columns) == ["metric", "mean", "std", "median"]
    assert summary.loc[summary["metric"] == "denoise_is_improved", "mean"].iloc[0] == (
        2 / 3
    )
    assert summary.loc[summary["metric"] == "input_crosstalk_mae", "median"].iloc[0] == 3.0


def test_build_overview_row_count_matches_specs() -> None:
    n = 5
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(n, 2)).astype(np.float32)
    embeddings = [("spatial", emb), ("raw_umap", emb), ("denoise_umap", emb)]
    base_specs = [
        {"label": "structure.input_leiden", "values": np.array(["0"] * n)},
        {"label": "structure.denoise_leiden", "values": np.array(["1"] * n)},
    ]
    fig = build_overview(embeddings, base_specs, title="t")
    assert len(fig.axes) >= len(base_specs) * len(embeddings)

    with_meta = base_specs + [
        {
            "label": "metadata.mapped_source_dataset",
            "values": np.array(["A", "B", "A", "B", "A"]),
        }
    ]
    fig2 = build_overview(embeddings, with_meta, title="t")
    assert len(fig2.axes) >= len(with_meta) * len(embeddings)
