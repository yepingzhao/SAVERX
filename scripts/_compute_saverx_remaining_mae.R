#!/usr/bin/env Rscript

args <- commandArgs(trailingOnly = TRUE)

parse_args <- function(args) {
  opts <- list(
    saverx_rds = NULL,
    target_mtx = NULL,
    genes = NULL,
    cells = NULL,
    output_csv = NULL,
    metadata_json = NULL,
    block_size = 256L,
    denoised_mtx_out = NULL,
    denoised_matrix = "estimate"
  )

  i <- 1L
  while (i <= length(args)) {
    key <- args[[i]]
    if (!startsWith(key, "--")) {
      stop("Unexpected positional argument: ", key, call. = FALSE)
    }
    if (i == length(args)) {
      stop("Missing value for argument: ", key, call. = FALSE)
    }
    value <- args[[i + 1L]]
    name <- substring(key, 3L)
    if (name == "saverx-rds") opts$saverx_rds <- value
    else if (name == "target-mtx") opts$target_mtx <- value
    else if (name == "genes") opts$genes <- value
    else if (name == "cells") opts$cells <- value
    else if (name == "output-csv") opts$output_csv <- value
    else if (name == "metadata-json") opts$metadata_json <- value
    else if (name == "block-size") opts$block_size <- as.integer(value)
    else if (name == "denoised-mtx-out") opts$denoised_mtx_out <- value
    else if (name == "denoised-matrix") opts$denoised_matrix <- value
    else stop("Unknown argument: ", key, call. = FALSE)
    i <- i + 2L
  }

required <- c("saverx_rds", "target_mtx", "genes", "cells", "output_csv", "metadata_json")
  missing <- required[vapply(required, function(name) is.null(opts[[name]]), logical(1))]
  if (length(missing) > 0L) {
    stop("Missing required argument(s): ", paste(missing, collapse = ", "), call. = FALSE)
  }
  if (is.na(opts$block_size) || opts$block_size < 1L) {
    stop("--block-size must be a positive integer", call. = FALSE)
  }
  opts
}

validate_named_matrix <- function(matrix, name) {
  if (is.null(dim(matrix)) || length(dim(matrix)) != 2L) {
    stop(name, " must be a two-dimensional matrix", call. = FALSE)
  }
  if (is.null(rownames(matrix)) || is.null(colnames(matrix))) {
    stop(name, " must have rownames and colnames for gene/cell alignment", call. = FALSE)
  }
}

compute_remaining <- function(pred, target, block_size) {
  n_cells <- ncol(target)
  remaining <- rep(NA_real_, n_cells)
  nonfinite_count <- integer(n_cells)

  starts <- seq.int(1L, n_cells, by = block_size)
  for (start in starts) {
    end <- min(start + block_size - 1L, n_cells)
    idx <- seq.int(start, end)
    pred_block <- as.matrix(pred[, idx, drop = FALSE])
    target_block <- as.matrix(target[, idx, drop = FALSE])
    finite <- is.finite(pred_block)
    nonfinite_count[idx] <- colSums(!finite)
    diff <- abs(pred_block - target_block)
    diff[!finite] <- NA_real_
    remaining[idx] <- colMeans(diff, na.rm = FALSE)
  }

  list(remaining = remaining, nonfinite_count = nonfinite_count)
}

opts <- parse_args(args)

if (!requireNamespace("Matrix", quietly = TRUE)) {
  stop("R package Matrix is required", call. = FALSE)
}
if (!requireNamespace("jsonlite", quietly = TRUE)) {
  stop("R package jsonlite is required", call. = FALSE)
}

saverx <- readRDS(opts$saverx_rds)
if (!is.list(saverx) || is.null(saverx$estimate) || is.null(saverx$est.before.shrinkage)) {
  stop("SAVERX RDS must contain estimate and est.before.shrinkage", call. = FALSE)
}

estimate <- saverx$estimate
before <- saverx$est.before.shrinkage
validate_named_matrix(estimate, "estimate")
validate_named_matrix(before, "est.before.shrinkage")

target <- Matrix::readMM(opts$target_mtx)
genes <- readLines(opts$genes, warn = FALSE)
cells <- readLines(opts$cells, warn = FALSE)
if (nrow(target) != length(genes)) {
  stop("Target gene names do not match target matrix rows", call. = FALSE)
}
if (ncol(target) != length(cells)) {
  stop("Target cell names do not match target matrix columns", call. = FALSE)
}
rownames(target) <- genes
colnames(target) <- cells

common_genes <- rownames(estimate)[rownames(estimate) %in% rownames(target)]
common_cells <- colnames(estimate)[colnames(estimate) %in% colnames(target)]
common_genes <- common_genes[common_genes %in% rownames(before)]
common_cells <- common_cells[common_cells %in% colnames(before)]

if (length(common_genes) == 0L) {
  stop("No common genes between h5ad target and SAVERX matrices", call. = FALSE)
}
if (length(common_cells) == 0L) {
  stop("No common cells between h5ad target and SAVERX matrices", call. = FALSE)
}

target <- target[common_genes, common_cells, drop = FALSE]
estimate <- estimate[common_genes, common_cells, drop = FALSE]
before <- before[common_genes, common_cells, drop = FALSE]

estimate_mae <- compute_remaining(estimate, target, opts$block_size)
before_mae <- compute_remaining(before, target, opts$block_size)

out <- data.frame(
  cell_id = common_cells,
  remaining_estimate_crosstalk_mae = estimate_mae$remaining,
  estimate_nonfinite_gene_count = estimate_mae$nonfinite_count,
  remaining_est_before_shrinkage_crosstalk_mae = before_mae$remaining,
  est_before_shrinkage_nonfinite_gene_count = before_mae$nonfinite_count,
  stringsAsFactors = FALSE
)

dir.create(dirname(opts$output_csv), recursive = TRUE, showWarnings = FALSE)
write.csv(out, opts$output_csv, row.names = FALSE, na = "")

metadata <- list(
  h5ad_gene_count = length(genes),
  aligned_gene_count = length(common_genes),
  excluded_h5ad_gene_count = length(genes) - length(common_genes),
  h5ad_cell_count = length(cells),
  aligned_cell_count = length(common_cells),
  excluded_h5ad_cell_count = length(cells) - length(common_cells),
  aligned_genes = common_genes,
  aligned_cells = common_cells
)
json <- jsonlite::toJSON(metadata, auto_unbox = TRUE, pretty = TRUE)
writeLines(json, opts$metadata_json)

if (!is.null(opts$denoised_mtx_out)) {
  if (!opts$denoised_matrix %in% c("estimate", "est.before.shrinkage")) {
    stop("--denoised-matrix must be 'estimate' or 'est.before.shrinkage'", call. = FALSE)
  }
  chosen <- if (opts$denoised_matrix == "estimate") estimate else before
  chosen[!is.finite(as.matrix(chosen))] <- 0
  dir.create(dirname(opts$denoised_mtx_out), recursive = TRUE, showWarnings = FALSE)
  Matrix::writeMM(methods::as(chosen, "CsparseMatrix"), opts$denoised_mtx_out)
  genes_out <- paste0(opts$denoised_mtx_out, ".genes.tsv")
  cells_out <- paste0(opts$denoised_mtx_out, ".cells.tsv")
  writeLines(common_genes, genes_out)
  writeLines(common_cells, cells_out)
}
