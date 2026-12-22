# Fit the deposited OCR-Stats model on complete positive calibration wells, one physical
# cell sample at a time. Individual held wells and subsequent injections are never passed.
args <- commandArgs(trailingOnly = TRUE)
root <- args[1]
site <- args[2]
.libPaths(c(file.path(root, "repro/R_library"), .libPaths()))
suppressPackageStartupMessages({library(data.table); library(dplyr); library(quantreg)})
src <- file.path(root, "source/OCR-Stats/src/r/functions")
source(file.path(src, "useful_functions.R"))
source(file.path(src, "fit_function.R"))
tab <- fread(file.path(root, site, "domain_calibration_long.csv"))
tab[, Interval := factor(Interval)]
tab[, well := factor(well)]
results <- list()
for (sample in unique(tab$cell_culture)) {
    local <- droplevels(tab[cell_culture == sample])
    for (method in c("LR", "RR")) {
        fit <- tryCatch(fit_function(local, Method = method), error=function(e) e)
        if (!inherits(fit, "error")) {
            terms <- fit$coefficients
            # summary.lm calls its first coefficient column Estimate; summary.rq calls it Value.
            column <- intersect(c("Estimate","Value"), names(terms))
            stopifnot(length(column)==1)
            shift <- terms[[column]][terms$Parameter=="IntervalInt2"] -
                     terms[[column]][terms$Parameter=="IntervalInt1"]
            engine <- "original_fit_function"
        } else {
            # A singular standard-error estimate in an exactly tied group need not
            # prevent the published point regression from returning coefficients.
            formula <- if (uniqueN(local$well)>1) log(OCR) ~ -1 + Interval + well else log(OCR) ~ -1 + Interval
            fitted <- if (method=="RR") rq(formula, data=local) else lm(formula, data=local)
            pars <- coef(fitted)
            shift <- unname(pars["IntervalInt2"] - pars["IntervalInt1"])
            engine <- paste("same_point_equation",conditionMessage(fit),sep="/")
        }
        stopifnot(length(shift)==1, is.finite(shift))
        results[[length(results)+1]] <- data.table(group=sample, model=method, log_ratio=shift, engine=engine)
    }
}
fwrite(rbindlist(results), file.path(root, site, "domain_native_fits.csv"))
