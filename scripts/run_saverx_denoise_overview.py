#!/usr/bin/env python
"""End-to-end SAVERX denoise: run SAVERX (optional), compute per-cell metrics,
emit detail/summary CSVs and an overview.png matching xc_plot_stereocell_denoise."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import anndata as ad
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.io
import scipy.sparse as sp
from matplotlib.figure import Figure
from sklearn.decomposition import PCA


PRIMARY_CHOICES = ("estimate", "est.before.shrinkage")
MATRIX_COLUMN_NAMES = {
    "estimate": "estimate",
    "est.before.shrinkage": "est_before_shrinkage",
}

_MPL_POINT_SIZE = 1.0
_POINT_ALPHA = 0.80
_MPL_CONTINUOUS_CMAP = "viridis"
_MAX_SUBPLOT_LEGEND_CATEGORIES = 10
_FORCE_LEGEND_LABELS = {
    "structure.input_leiden",
    "structure.denoise_leiden",
    "metadata.mapped_source_dataset",
}
_MAPPED_SOURCE_DATASET_PALETTE: Tuple[Tuple[float, float, float, float], ...] = (
    (0.89, 0.10, 0.11, 1.0),
    (0.20, 0.63, 0.17, 1.0),
    (0.12, 0.47, 0.71, 1.0),
    (1.00, 0.50, 0.00, 1.0),
    (0.60, 0.31, 0.64, 1.0),
    (0.89, 0.47, 0.76, 1.0),
    (0.65, 0.34, 0.16, 1.0),
    (0.50, 0.50, 0.50, 1.0),
    (0.74, 0.74, 0.13, 1.0),
    (0.09, 0.75, 0.81, 1.0),
)


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-end SAVERX denoise + evaluation + overview."
    )
    parser.add_argument(
        "--input-h5ad",
        default="data/stereo-cell/mixed/mixed_maped.h5ad",
    )
    parser.add_argument(
        "--output-dir",
        default="results/saverx_mixed_maped",
    )
    parser.add_argument(
        "--saverx-rds",
        default=None,
        help="Defaults to <output-dir>/mixed_maped_saverx_denoised.rds",
    )
    parser.add_argument(
        "--viz-subdir",
        default="mae_viz",
        help="Subdirectory under --output-dir for CSV/PNG outputs.",
    )
    parser.add_argument("--target-layer", default="source")
    parser.add_argument("--spatial-key", default="spatial")
    parser.add_argument("--primary-matrix", choices=PRIMARY_CHOICES, default="estimate")
    parser.add_argument("--leiden-resolution", type=float, default=1.0)
    parser.add_argument("--n-neighbors", type=int, default=15)
    parser.add_argument("--hvg-topn", type=int, default=2000)
    parser.add_argument("--pca-components", type=int, default=50)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument(
        "--skip-saverx",
        action="store_true",
        help="Skip SAVERX run even if RDS is missing (will fail later if absent).",
    )
    parser.add_argument(
        "--run-saverx-shell",
        default=None,
        help="Path to run_saverx_h5ad.sh; auto-invoked if RDS missing and --skip-saverx not set.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


# --------------------------------------------------------------------------- #
# I/O helpers
# --------------------------------------------------------------------------- #


def _as_csr_float64(matrix) -> sp.csr_matrix:
    if sp.issparse(matrix):
        return matrix.tocsr().astype(np.float64)
    return sp.csr_matrix(np.asarray(matrix, dtype=np.float64))


def _require_layer(adata: ad.AnnData, layer_key: str):
    if layer_key not in adata.layers:
        available = sorted(str(key) for key in adata.layers.keys())
        raise KeyError(
            f"adata.layers is missing '{layer_key}'. Available layers: {available}"
        )
    layer = adata.layers[layer_key]
    if tuple(layer.shape) != tuple(adata.shape):
        raise ValueError(
            f"adata.layers['{layer_key}'] shape must match adata.X shape; "
            f"got layer={tuple(layer.shape)}, adata={tuple(adata.shape)}."
        )
    return layer


def _write_named_matrix_market(
    matrix,
    *,
    genes: np.ndarray,
    cells: np.ndarray,
    mtx_path: Path,
    genes_path: Path,
    cells_path: Path,
) -> None:
    sparse = _as_csr_float64(matrix)
    scipy.io.mmwrite(mtx_path, sparse.tocoo())
    genes_path.write_text("\n".join(map(str, genes.tolist())) + "\n", encoding="utf-8")
    cells_path.write_text("\n".join(map(str, cells.tolist())) + "\n", encoding="utf-8")


def _run_r_helper(
    *,
    saverx_rds: Path,
    target_mtx: Path,
    genes: Path,
    cells: Path,
    output_csv: Path,
    metadata_json: Path,
    denoised_mtx_out: Path,
    denoised_matrix: str,
    rscript: str,
    block_size: int,
) -> Tuple[pd.DataFrame, dict]:
    helper = Path(__file__).with_name("_compute_saverx_remaining_mae.R")
    cmd = [
        rscript,
        str(helper),
        "--saverx-rds",
        str(saverx_rds),
        "--target-mtx",
        str(target_mtx),
        "--genes",
        str(genes),
        "--cells",
        str(cells),
        "--output-csv",
        str(output_csv),
        "--metadata-json",
        str(metadata_json),
        "--block-size",
        str(block_size),
        "--denoised-mtx-out",
        str(denoised_mtx_out),
        "--denoised-matrix",
        str(denoised_matrix),
    ]
    subprocess.run(cmd, check=True)
    metadata = json.loads(metadata_json.read_text(encoding="utf-8"))
    return pd.read_csv(output_csv), metadata


def _align_subset(
    adata: ad.AnnData,
    matrix,
    cell_ids: np.ndarray,
    gene_ids: np.ndarray,
) -> sp.csr_matrix:
    obs_names = pd.Index(adata.obs_names.astype(str))
    var_names = pd.Index(adata.var_names.astype(str))
    cell_pos = obs_names.get_indexer(cell_ids.astype(str))
    gene_pos = var_names.get_indexer(gene_ids.astype(str))
    if (cell_pos < 0).any() or (gene_pos < 0).any():
        raise ValueError("R helper returned cells/genes not present in h5ad.")
    return _as_csr_float64(matrix)[cell_pos, :][:, gene_pos]


def _read_denoised_mtx(
    mtx_path: Path,
    cell_ids: np.ndarray,
    gene_ids: np.ndarray,
) -> sp.csr_matrix:
    matrix = scipy.io.mmread(str(mtx_path)).tocsr().astype(np.float64)
    saved_genes = (mtx_path.parent / (mtx_path.name + ".genes.tsv")).read_text(
        encoding="utf-8"
    ).splitlines()
    saved_cells = (mtx_path.parent / (mtx_path.name + ".cells.tsv")).read_text(
        encoding="utf-8"
    ).splitlines()
    if matrix.shape != (len(saved_genes), len(saved_cells)):
        raise ValueError(
            f"Denoised mtx shape {matrix.shape} mismatches genes/cells "
            f"({len(saved_genes)},{len(saved_cells)})."
        )
    gene_idx = pd.Index(saved_genes).get_indexer(gene_ids.astype(str))
    cell_idx = pd.Index(saved_cells).get_indexer(cell_ids.astype(str))
    if (gene_idx < 0).any() or (cell_idx < 0).any():
        raise ValueError("Denoised mtx missing aligned genes/cells.")
    # gene-by-cell -> select genes (rows) and cells (cols) -> transpose to cells x genes
    return matrix[gene_idx, :][:, cell_idx].T.tocsr()


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #


def _row_mean_abs_diff(left: sp.csr_matrix, right: sp.csr_matrix) -> np.ndarray:
    if tuple(left.shape) != tuple(right.shape):
        raise ValueError(f"Shape mismatch: {left.shape} vs {right.shape}")
    diff = left - right
    if sp.issparse(diff):
        diff = diff.tocsr()
        diff.data = np.abs(diff.data)
        return np.asarray(diff.sum(axis=1)).ravel() / float(left.shape[1])
    return np.abs(np.asarray(diff)).mean(axis=1)


def compute_supervised_metrics(
    input_matrix: sp.csr_matrix,
    denoised_matrix: sp.csr_matrix,
    target_matrix: sp.csr_matrix,
    *,
    eps: float = 1e-8,
) -> Dict[str, np.ndarray]:
    input_mae = _row_mean_abs_diff(input_matrix, target_matrix).astype(np.float32)
    remaining_mae = _row_mean_abs_diff(denoised_matrix, target_matrix).astype(np.float32)
    removed_mae = (input_mae - remaining_mae).astype(np.float32)
    rate = np.divide(
        removed_mae,
        input_mae,
        out=np.zeros_like(removed_mae, dtype=np.float32),
        where=input_mae > float(eps),
    ).astype(np.float32)
    return {
        "input_crosstalk_mae": input_mae,
        "remaining_crosstalk_mae": remaining_mae,
        "removed_crosstalk_mae": removed_mae,
        "denoise_improvement_rate": rate,
        "denoise_is_improved": rate > 0.0,
    }


def build_summary(detail: pd.DataFrame, metric_columns: Sequence[str]) -> pd.DataFrame:
    rows: List[Dict[str, float]] = []
    for column in metric_columns:
        values = detail[column]
        if pd.api.types.is_bool_dtype(values):
            values = values.astype(np.int64)
        values = pd.to_numeric(values, errors="coerce")
        rows.append(
            {
                "metric": column,
                "mean": float(values.mean(skipna=True)),
                "std": float(values.std(skipna=True)),
                "median": float(values.median(skipna=True)),
            }
        )
    return pd.DataFrame(rows, columns=["metric", "mean", "std", "median"])


# --------------------------------------------------------------------------- #
# Embedding / clustering
# --------------------------------------------------------------------------- #


def _embed_and_cluster(
    matrix: sp.csr_matrix,
    *,
    var_names: np.ndarray,
    hvg_topn: int,
    pca_components: int,
    n_neighbors: int,
    leiden_resolution: float,
    random_seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    work = ad.AnnData(
        X=matrix.copy(),
        var=pd.DataFrame(index=var_names.astype(str)),
    )
    sc.pp.normalize_total(work, target_sum=1e4)
    sc.pp.log1p(work)
    if hvg_topn > 0 and work.n_vars > hvg_topn:
        sc.pp.highly_variable_genes(work, n_top_genes=int(hvg_topn))
        work = work[:, work.var["highly_variable"].to_numpy(dtype=bool)].copy()

    n_obs = int(work.n_obs)
    actual_pcs = max(1, min(int(pca_components), n_obs - 1, int(work.n_vars)))
    dense = work.X.toarray() if sp.issparse(work.X) else np.asarray(work.X)
    dense = np.asarray(dense, dtype=np.float32)
    pca = PCA(n_components=actual_pcs, svd_solver="auto", random_state=random_seed)
    work.obsm["X_pca"] = pca.fit_transform(dense).astype(np.float32)

    actual_neighbors = max(2, min(int(n_neighbors), n_obs - 1))
    sc.pp.neighbors(
        work,
        n_neighbors=actual_neighbors,
        use_rep="X_pca",
        random_state=random_seed,
    )
    sc.tl.umap(work, random_state=random_seed)
    sc.tl.leiden(
        work,
        resolution=float(leiden_resolution),
        flavor="igraph",
        n_iterations=2,
        directed=False,
    )
    umap = np.asarray(work.obsm["X_umap"], dtype=np.float32)
    leiden = work.obs["leiden"].astype(str).to_numpy()
    return umap, leiden


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #


def _categorical_color_map(
    categories: Sequence[str],
    label: Optional[str] = None,
) -> Dict[str, Tuple[float, ...]]:
    unique = list(dict.fromkeys([str(c) for c in categories]))
    if label == "metadata.mapped_source_dataset":
        return {
            c: _MAPPED_SOURCE_DATASET_PALETTE[i % len(_MAPPED_SOURCE_DATASET_PALETTE)]
            for i, c in enumerate(unique)
        }
    colors = plt.cm.tab20(np.linspace(0, 1, max(len(unique), 1)))
    return {c: tuple(colors[i % len(colors)]) for i, c in enumerate(unique)}


def _plot_cell(ax, embedding, values, title, *, label, force_legend) -> None:
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    categories = np.asarray(values).astype(str)
    color_map = _categorical_color_map(categories, label=label)
    unique = list(dict.fromkeys(categories.tolist()))
    for cat in unique:
        mask = categories == cat
        ax.scatter(
            embedding[mask, 0],
            embedding[mask, 1],
            s=_MPL_POINT_SIZE,
            alpha=_POINT_ALPHA,
            color=color_map[cat],
            label=cat,
            linewidths=0,
        )
    if force_legend or len(unique) <= _MAX_SUBPLOT_LEGEND_CATEGORIES:
        kw = {
            "fontsize": 6 if force_legend else 7,
            "frameon": False,
            "markerscale": 3.0,
            "handletextpad": 0.3,
            "borderaxespad": 0.0,
        }
        if force_legend:
            ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), **kw)
        else:
            ax.legend(loc="best", **kw)


def build_overview(
    embeddings: Sequence[Tuple[str, np.ndarray]],
    color_specs: Sequence[Dict[str, object]],
    title: str,
) -> Figure:
    rows = len(color_specs)
    cols = len(embeddings)
    fig, axes = plt.subplots(
        rows, cols, figsize=(5.2 * cols, 4.8 * rows), dpi=120, squeeze=False
    )
    fig.suptitle(title, fontsize=14)
    has_forced_legend = False
    for r, spec in enumerate(color_specs):
        label = str(spec["label"])
        values = np.asarray(spec["values"])
        force_legend = label in _FORCE_LEGEND_LABELS
        has_forced_legend = has_forced_legend or force_legend
        for c, (name, emb) in enumerate(embeddings):
            _plot_cell(
                axes[r, c],
                emb,
                values,
                f"{name} | {label}",
                label=label,
                force_legend=force_legend,
            )
    right_bound = 0.93 if has_forced_legend else 0.99
    fig.tight_layout(rect=(0.01, 0.01, right_bound, 0.97))
    return fig


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def _maybe_run_saverx(
    *,
    input_h5ad: Path,
    output_dir: Path,
    saverx_rds: Path,
    skip: bool,
    shell_path: Optional[Path],
) -> None:
    if saverx_rds.exists():
        return
    if skip:
        raise FileNotFoundError(
            f"--skip-saverx set but RDS not found at {saverx_rds}."
        )
    shell = shell_path or (Path(__file__).with_name("run_saverx_h5ad.sh"))
    if not shell.exists():
        raise FileNotFoundError(f"SAVERX shell wrapper not found at {shell}.")
    subprocess.run(
        ["bash", str(shell), str(input_h5ad), str(output_dir), str(saverx_rds)],
        check=True,
    )


def main(argv: Iterable[str] | None = None) -> None:
    args = parse_args(argv)
    input_h5ad = Path(args.input_h5ad)
    output_dir = Path(args.output_dir)
    saverx_rds = (
        Path(args.saverx_rds)
        if args.saverx_rds
        else output_dir / "mixed_maped_saverx_denoised.rds"
    )
    viz_dir = output_dir / args.viz_subdir
    viz_dir.mkdir(parents=True, exist_ok=True)

    _maybe_run_saverx(
        input_h5ad=input_h5ad,
        output_dir=output_dir,
        saverx_rds=saverx_rds,
        skip=args.skip_saverx,
        shell_path=Path(args.run_saverx_shell) if args.run_saverx_shell else None,
    )

    adata = ad.read_h5ad(input_h5ad)
    target_layer = _require_layer(adata, args.target_layer)

    with tempfile.TemporaryDirectory(prefix="saverx_overview_") as tmp:
        tmpdir = Path(tmp)
        target_mtx = tmpdir / "target_gene_by_cell.mtx"
        genes_path = tmpdir / "genes.tsv"
        cells_path = tmpdir / "cells.tsv"
        remaining_csv = tmpdir / "remaining_mae.csv"
        metadata_json = tmpdir / "alignment.json"
        denoised_mtx = tmpdir / "denoised_gene_by_cell.mtx"
        _write_named_matrix_market(
            _as_csr_float64(target_layer).T,
            genes=np.asarray(adata.var_names.astype(str)),
            cells=np.asarray(adata.obs_names.astype(str)),
            mtx_path=target_mtx,
            genes_path=genes_path,
            cells_path=cells_path,
        )
        _, r_metadata = _run_r_helper(
            saverx_rds=saverx_rds,
            target_mtx=target_mtx,
            genes=genes_path,
            cells=cells_path,
            output_csv=remaining_csv,
            metadata_json=metadata_json,
            denoised_mtx_out=denoised_mtx,
            denoised_matrix=args.primary_matrix,
            rscript=args.rscript,
            block_size=args.block_size,
        )
        cell_ids = np.asarray(r_metadata["aligned_cells"], dtype=str)
        gene_ids = np.asarray(r_metadata["aligned_genes"], dtype=str)
        input_matrix = _align_subset(adata, adata.X, cell_ids, gene_ids)
        target_matrix = _align_subset(adata, target_layer, cell_ids, gene_ids)
        denoised_matrix = _read_denoised_mtx(denoised_mtx, cell_ids, gene_ids)

    metrics = compute_supervised_metrics(input_matrix, denoised_matrix, target_matrix)

    raw_umap, input_leiden = _embed_and_cluster(
        input_matrix,
        var_names=gene_ids,
        hvg_topn=args.hvg_topn,
        pca_components=args.pca_components,
        n_neighbors=args.n_neighbors,
        leiden_resolution=args.leiden_resolution,
        random_seed=args.random_seed,
    )
    denoise_umap, denoise_leiden = _embed_and_cluster(
        denoised_matrix,
        var_names=gene_ids,
        hvg_topn=args.hvg_topn,
        pca_components=args.pca_components,
        n_neighbors=args.n_neighbors,
        leiden_resolution=args.leiden_resolution,
        random_seed=args.random_seed,
    )

    obs_pos = pd.Index(adata.obs_names.astype(str)).get_indexer(cell_ids)
    if args.spatial_key in adata.obsm:
        spatial = np.asarray(adata.obsm[args.spatial_key], dtype=np.float32)[obs_pos]
    elif {"centroid_x", "centroid_y"}.issubset(adata.obs.columns):
        spatial = adata.obs[["centroid_x", "centroid_y"]].to_numpy(dtype=np.float32)[obs_pos]
    else:
        raise KeyError(
            f"Missing adata.obsm['{args.spatial_key}'] and centroid_x/centroid_y fallback."
        )
    spatial = spatial[:, :2]

    detail = pd.DataFrame(
        {
            "cell_id": cell_ids,
            "x_spatial": spatial[:, 0],
            "y_spatial": spatial[:, 1],
            "x_raw_umap": raw_umap[:, 0],
            "y_raw_umap": raw_umap[:, 1],
            "x_denoise_umap": denoise_umap[:, 0],
            "y_denoise_umap": denoise_umap[:, 1],
            "input_leiden": input_leiden,
            "denoise_leiden": denoise_leiden,
            "input_crosstalk_mae": metrics["input_crosstalk_mae"],
            "remaining_crosstalk_mae": metrics["remaining_crosstalk_mae"],
            "removed_crosstalk_mae": metrics["removed_crosstalk_mae"],
            "denoise_improvement_rate": metrics["denoise_improvement_rate"],
            "denoise_is_improved": metrics["denoise_is_improved"],
        }
    )
    for column in ("mapped_source_dataset", "mapped_source_label", "mixed_cell_label"):
        if column in adata.obs.columns:
            detail[column] = adata.obs[column].astype(str).to_numpy()[obs_pos]

    metric_columns = [
        "input_crosstalk_mae",
        "remaining_crosstalk_mae",
        "removed_crosstalk_mae",
        "denoise_improvement_rate",
        "denoise_is_improved",
    ]
    summary = build_summary(detail, metric_columns)

    detail.to_csv(viz_dir / "saverx_denoise_detail.csv", index=False)
    summary.to_csv(viz_dir / "saverx_denoise_summary.csv", index=False)

    embeddings = [
        ("spatial", spatial),
        ("raw_umap", raw_umap),
        ("denoise_umap", denoise_umap),
    ]
    color_specs: List[Dict[str, object]] = [
        {"label": "structure.input_leiden", "values": input_leiden},
        {"label": "structure.denoise_leiden", "values": denoise_leiden},
    ]
    if "mapped_source_dataset" in detail.columns:
        color_specs.append(
            {
                "label": "metadata.mapped_source_dataset",
                "values": detail["mapped_source_dataset"].to_numpy(),
            }
        )
    fig = build_overview(embeddings, color_specs, title="SAVERX denoise overview")
    overview_path = viz_dir / "overview.png"
    fig.savefig(overview_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
