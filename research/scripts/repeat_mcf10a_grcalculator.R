# Call the released Bioconductor GRmetrics numerical function, including its stock F-test.
args <- commandArgs(trailingOnly = TRUE)
source(args[1])
samples <- read.csv(args[2], stringsAsFactors = FALSE)
samples$concentration <- samples$dose
samples$log10_concentration <- log10(samples$dose)
samples$GRvalue <- samples$gr
samples$rel_cell_count <- samples$count / samples$control
samples$ctrl_cell_doublings <- log2(samples$control / samples$time0)
fits <- list()
for (mode in c("separate", "pooled")) {
    samples$experiment <- factor(samples[[mode]])
    for (force in c(FALSE, TRUE)) {
        parameters <- .GRlogisticFit(samples, character(), force = force)
        fits[[length(fits) + 1L]] <- data.frame(
            method = paste("GRmetrics_R", mode, if (force) "force" else "default", sep = "/"),
            mode = mode, key = as.character(parameters$experiment),
            flat = parameters$fit_GR == "flat", constant = parameters$flat_fit_GR,
            infimum = parameters$GRinf, midpoint = parameters$GEC50,
            slope = parameters$h_GR, pvalue = parameters$pval_GR)
    }
}
write.csv(do.call(rbind, fits), args[3], row.names = FALSE)
