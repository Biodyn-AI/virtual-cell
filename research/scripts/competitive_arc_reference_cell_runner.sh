#!/usr/bin/env bash
# R is extracted locally from pinned Ubuntu packages; the installed system is untouched.
set -euo pipefail
stage=${1:?provide the directory containing the extracted R packages}
input=${2:?provide the twice-gzipped Seurat RData object}
state=${3:?provide the cell state}
out=${4:?provide an output directory}
mkdir -p "$out"
export R_HOME="$stage/usr/lib/R" R_LIBS="$stage/usr/lib/R/library:$stage/usr/lib/R/site-library"
export LD_LIBRARY_PATH="$R_HOME/lib:$stage/usr/lib/x86_64-linux-gnu:$stage/usr/lib/x86_64-linux-gnu/blas:$stage/usr/lib/x86_64-linux-gnu/lapack"
export R_DEFAULT_PACKAGES=NULL OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$R_HOME/bin/exec/R" --vanilla --slave -f "$(dirname "$0")/competitive_arc_reference_cells.R" --args "$input" "$state" "$out"
