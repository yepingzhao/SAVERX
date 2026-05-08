#!/usr/bin/env Rscript

parse_args <- function(args) {
  opts <- list(
    input = "data/stereo-cell/mixed/mixed_maped.h5ad",
    output_dir = "results/saverx_mixed_maped",
    output = NULL,
    layer = NULL,
    python = Sys.getenv("H5AD_PYTHON", "python"),
    ncores = 1L,
    batch_size = NULL,
    is_large_data = TRUE,
    force = FALSE,
    convert_only = FALSE
  )

  i <- 1L
  while (i <= length(args)) {
    arg <- args[[i]]
    if (!startsWith(arg, "--")) {
      stop("Unexpected positional argument: ", arg, call. = FALSE)
    }
    key <- substring(arg, 3L)
    if (key %in% c("force", "no-large-data", "convert-only")) {
      if (key == "force") opts$force <- TRUE
      if (key == "no-large-data") opts$is_large_data <- FALSE
      if (key == "convert-only") opts$convert_only <- TRUE
      i <- i + 1L
      next
    }
    if (i == length(args)) {
      stop("Missing value for argument: ", arg, call. = FALSE)
    }
    value <- args[[i + 1L]]
    if (key == "input") opts$input <- value
    else if (key == "output-dir") opts$output_dir <- value
    else if (key == "output") opts$output <- value
    else if (key == "layer") opts$layer <- value
    else if (key == "python") opts$python <- value
    else if (key == "ncores") opts$ncores <- as.integer(value)
    else if (key == "batch-size") opts$batch_size <- as.integer(value)
    else stop("Unknown argument: ", arg, call. = FALSE)
    i <- i + 2L
  }

  if (is.na(opts$ncores) || opts$ncores < 1L) {
    stop("--ncores must be a positive integer", call. = FALSE)
  }
  if (!is.null(opts$batch_size) && (is.na(opts$batch_size) || opts$batch_size < 1L)) {
    stop("--batch-size must be a positive integer", call. = FALSE)
  }
  if (is.null(opts$output)) {
    opts$output <- file.path(opts$output_dir, "mixed_maped_saverx_denoised.rds")
  }
  opts
}

write_conversion_script <- function(path) {
  script <- c(
    "import argparse",
    "import os",
    "import numpy as np",
    "import scipy.io",
    "import scipy.sparse as sp",
    "import anndata as ad",
    "",
    "parser = argparse.ArgumentParser()",
    "parser.add_argument('--input', required=True)",
    "parser.add_argument('--output-dir', required=True)",
    "parser.add_argument('--layer', default='')",
    "parser.add_argument('--force', action='store_true')",
    "args = parser.parse_args()",
    "",
    "os.makedirs(args.output_dir, exist_ok=True)",
    "matrix_path = os.path.join(args.output_dir, 'counts_gene_by_cell.mtx')",
    "genes_path = os.path.join(args.output_dir, 'genes.tsv')",
    "cells_path = os.path.join(args.output_dir, 'cells.tsv')",
    "",
    "if not args.force and all(os.path.exists(p) for p in [matrix_path, genes_path, cells_path]):",
    "    print('Using existing converted matrix:', matrix_path)",
    "    raise SystemExit(0)",
    "",
    "adata = ad.read_h5ad(args.input)",
    "if args.layer:",
    "    if args.layer not in adata.layers:",
    "        raise SystemExit('Layer not found: %s' % args.layer)",
    "    x = adata.layers[args.layer]",
    "else:",
    "    x = adata.X",
    "",
    "if not sp.issparse(x):",
    "    x = sp.csr_matrix(x)",
    "else:",
    "    x = x.tocsr()",
    "",
    "if x.shape != adata.shape:",
    "    raise SystemExit('Matrix shape does not match AnnData shape')",
    "",
    "x = x.T.tocoo()",
    "x.data = x.data.astype(np.float64, copy=False)",
    "scipy.io.mmwrite(matrix_path, x)",
    "",
    "with open(genes_path, 'w') as f:",
    "    for name in adata.var_names.astype(str):",
    "        f.write(name + '\\n')",
    "with open(cells_path, 'w') as f:",
    "    for name in adata.obs_names.astype(str):",
    "        f.write(name + '\\n')",
    "",
    "print('Converted h5ad to gene-by-cell Matrix Market:')",
    "print('  input_shape_cells_by_genes=%s' % (adata.shape,))",
    "print('  output_matrix=%s' % matrix_path)",
    "print('  genes=%s' % genes_path)",
    "print('  cells=%s' % cells_path)"
  )
  writeLines(script, path)
}

opts <- parse_args(commandArgs(trailingOnly = TRUE))
required_packages <- c("Matrix", "SAVERX", "SAVER", "data.table", "reticulate")
missing_packages <- required_packages[!vapply(required_packages, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing_packages) > 0L) {
  stop(
    "Missing required R package(s): ",
    paste(missing_packages, collapse = ", "),
    ". Install them in the SAVERX R environment before running.",
    call. = FALSE
  )
}

input_path <- normalizePath(opts$input, mustWork = TRUE)
output_dir <- if (grepl("^/", opts$output_dir)) {
  opts$output_dir
} else {
  file.path(getwd(), opts$output_dir)
}
output_dir <- normalizePath(output_dir, mustWork = FALSE)
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
output_path <- if (grepl("^/", opts$output)) {
  opts$output
} else {
  file.path(getwd(), opts$output)
}
output_path <- normalizePath(output_path, mustWork = FALSE)

conversion_script <- file.path(output_dir, "convert_h5ad_to_mtx.py")
write_conversion_script(conversion_script)

convert_args <- c(
  conversion_script,
  "--input", input_path,
  "--output-dir", output_dir
)
if (!is.null(opts$layer) && nzchar(opts$layer)) {
  convert_args <- c(convert_args, "--layer", opts$layer)
}
if (isTRUE(opts$force)) {
  convert_args <- c(convert_args, "--force")
}

message("Converting h5ad to a gene-by-cell sparse matrix...")
status <- system2(opts$python, convert_args)
if (!identical(status, 0L)) {
  stop("h5ad conversion failed. Check that --python can import anndata and scipy.", call. = FALSE)
}

suppressPackageStartupMessages(library(Matrix))

matrix_path <- file.path(output_dir, "counts_gene_by_cell.mtx")
genes_path <- file.path(output_dir, "genes.tsv")
cells_path <- file.path(output_dir, "cells.tsv")

message("Reading converted sparse matrix into R...")
counts <- Matrix::readMM(matrix_path)
counts <- Matrix::Matrix(counts, sparse = TRUE)
genes <- readLines(genes_path, warn = FALSE)
cells <- readLines(cells_path, warn = FALSE)

if (nrow(counts) != length(genes)) {
  stop("Gene name count does not match matrix rows", call. = FALSE)
}
if (ncol(counts) != length(cells)) {
  stop("Cell name count does not match matrix columns", call. = FALSE)
}

rownames(counts) <- make.unique(genes)
colnames(counts) <- make.unique(cells)

if (isTRUE(opts$convert_only)) {
  message("Conversion-only mode finished.")
  message("Converted matrix: ", matrix_path)
  quit(save = "no", status = 0L)
}

message("Running SAVERX without pretraining...")
old_wd <- getwd()
setwd(output_dir)
on.exit(setwd(old_wd), add = TRUE)

saverx_args <- list(
  data.matrix = counts,
  data.species = "Others",
  use.pretrain = FALSE,
  is.large.data = isTRUE(opts$is_large_data),
  ncores = opts$ncores
)
if (!is.null(opts$batch_size)) {
  saverx_args$batch_size <- opts$batch_size
}

result_file <- do.call(SAVERX::saverx, saverx_args)
result_file <- normalizePath(result_file, mustWork = TRUE)

if (!identical(normalizePath(output_path, mustWork = FALSE), result_file)) {
  dir.create(dirname(output_path), recursive = TRUE, showWarnings = FALSE)
  ok <- file.copy(result_file, output_path, overwrite = TRUE)
  if (!ok) {
    stop("Failed to copy final result to: ", output_path, call. = FALSE)
  }
}

message("SAVERX result file: ", result_file)
message("Stable output copy: ", output_path)
