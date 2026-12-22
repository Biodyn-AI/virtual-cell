# Run the pinned Seurat classifier on exact raw-count frequencies for each guide.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) stop("Usage: reference.R --verify | reference.R histogram.tsv.gz cutoffs.tsv")
if (as.character(utils::packageVersion("KernSmooth")) != "2.23.21") stop("Unexpected KernSmooth version")
ref <- new.env(parent = globalenv())
ref$bkde <- KernSmooth::bkde
for (expression in parse(args[[1]])) {
  if (is.call(expression) && identical(expression[[1]], as.name("<-")) &&
      as.character(expression[[2]])[1] %in% c("ClassifyCells", "LocalMaxima")) {
    eval(expression, envir = ref)
  }
}
stopifnot(is.function(ref$ClassifyCells), is.function(ref$LocalMaxima))
clr <- function(x) log1p(x / exp(mean(log1p(x))))
cutoff <- function(values, gene) {
  input <- matrix(clr(values), ncol = 1, dimnames = list(NULL, gene))
  calls <- suppressMessages(ref$ClassifyCells(data = input, q = 0.7))
  positive <- calls == gene
  if (!any(positive)) return(Inf)
  threshold <- min(values[positive])
  stopifnot(threshold > 0, identical(positive, values >= threshold))
  threshold
}
if (identical(args[[2]], "--verify")) {
  set.seed(3519)
  design <- sample(0:4, 4000, replace = TRUE)
  raw <- sapply(1:4, function(k) rpois(length(design), lambda = ifelse(design == k, 120, 9)))
  colnames(raw) <- paste0("guide", 1:4)
  direct <- suppressMessages(ref$ClassifyCells(apply(raw, 2, clr), 0.7))
  thresholds <- vapply(1:4, function(k) {
    freq <- table(raw[, k])
    cutoff(rep(as.integer(names(freq)), as.integer(freq)), colnames(raw)[k])
  }, numeric(1))
  positive <- sweep(raw, 2, thresholds, ">=")
  from_freq <- ifelse(rowSums(positive) == 1, colnames(raw)[max.col(positive)], ifelse(rowSums(positive) == 0, "Negative", "Doublet"))
  stopifnot(sum(rowSums(positive) == 1) > 10, identical(unname(direct), unname(from_freq)))
  cat("Full original classifier agrees with all 4,000 marginal-reconstructed calls\n")
} else {
  stopifnot(length(args) == 3)
  hist <- read.delim(gzfile(args[[2]]), stringsAsFactors = FALSE)
  cutoffs <- vapply(split(hist, hist$guide), function(x) cutoff(rep(x$raw_count, x$cells), x$guide[1]), numeric(1))
  write.table(data.frame(guide = names(cutoffs), threshold = as.numeric(cutoffs)), file = args[[3]], sep = "\t", quote = FALSE, row.names = FALSE)
}
