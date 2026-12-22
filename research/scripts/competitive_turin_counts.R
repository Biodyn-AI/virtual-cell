# Reproduce day-zero contrasts from the E-MTAB-14065 Monocle3 deposit without
# requiring its plotting and trajectory-fitting stack. The feature-only mode
# reads the serialized object and accesses only its row annotation.
suppressWarnings(suppressPackageStartupMessages(library(SingleCellExperiment)))

feature_annotation <- function(object) {
    ranges <- attr(object, "rowRanges", exact=TRUE)
    if (is.null(ranges)) {
        annotation <- attr(object, "elementMetadata", exact=TRUE)
        feature_ids <- rownames(annotation)
    } else {
        annotation <- S4Vectors::mcols(ranges)
        feature_ids <- names(ranges)
    }
    if (!"gene_short_name" %in% colnames(annotation)) stop("Missing original gene_short_name")
    symbols <- as.character(annotation[["gene_short_name"]])
    if (length(feature_ids) != length(symbols)) stop("Missing original feature identifiers")
    unique_symbols <- !is.na(symbols) & nzchar(trimws(symbols)) &
        !duplicated(symbols) & !duplicated(symbols, fromLast=TRUE)
    data.frame(feature_id=feature_ids,symbol=symbols,unique_symbol=unique_symbols)
}

count_assay <- function(object) {
    assays_list <- attr(attr(object, "assays", exact=TRUE), "data", exact=TRUE)
    if (!"counts" %in% names(assays_list)) stop("Missing raw counts assay")
    assays_list[["counts"]]
}

cohort_effects <- function(counts, features, cells, state, experiment, targets, minimum=15L, depth=53912) {
    eligible_pool <- which(cells$DD == "D0" & cells$sample_ID == state &
                           cells$experiment == experiment & cells$shRNA_gene %in% c("SCR",targets))
    if (!length(eligible_pool)) stop("Missing annotated cohort")
    raw_counts <- counts[, eligible_pool, drop=FALSE]
    if (!inherits(raw_counts, "sparseMatrix")) stop("Expected a sparse counts matrix")
    entries <- raw_counts@x
    if (any(!is.finite(entries) | entries < 0 | entries != floor(entries))) stop("Expected raw UMI counts")
    sizes <- Matrix::colSums(raw_counts)
    cells <- cells[eligible_pool[sizes > 0], , drop=FALSE]
    # Every feature contributes to the original cell library before ambiguous
    # symbols are discarded. Only downstream means require a dense matrix.
    raw_counts <- raw_counts[features$unique_symbol, sizes > 0, drop=FALSE]
    normalized <- raw_counts %*% Matrix::Diagonal(x=depth / sizes[sizes > 0])
    normalized@x <- log1p(normalized@x)
    symbols <- features$symbol[features$unique_symbol]
    coverage <- expand.grid(batch=sort(unique(cells$batch)), target=targets, stringsAsFactors=FALSE)
    coverage$target_cells <- coverage$control_cells <- integer(nrow(coverage))
    effects <- matrix(0, nrow=length(symbols), ncol=length(targets),dimnames=list(symbols, targets))
    weights <- setNames(numeric(length(targets)), targets)
    for (i in seq_len(nrow(coverage))) {
        batch <- coverage$batch[i]
        target <- coverage$target[i]
        treated <- which(cells$batch == batch & cells$shRNA_gene == target)
        control <- which(cells$batch == batch & cells$shRNA_gene == "SCR")
        coverage$target_cells[i] <- length(treated)
        coverage$control_cells[i] <- length(control)
        if (length(treated) < minimum || length(control) < minimum) next
        difference <- Matrix::rowMeans(normalized[, treated, drop=FALSE]) -
                      Matrix::rowMeans(normalized[, control, drop=FALSE])
        effects[, target] <- effects[, target] + length(treated) * difference
        weights[target] <- weights[target] + length(treated)
    }
    coverage$eligible <- coverage$target_cells >= minimum & coverage$control_cells >= minimum
    effects <- sweep(effects[, weights > 0, drop=FALSE],2,weights[weights > 0],"/")
    list(effects=effects, coverage=coverage)
}

run_turin <- function(args) {
    if (length(args) != 3L || !args[1] %in% c("features","effects"))
        stop("Usage: Rscript competitive_turin_counts.R features|effects original.rds output-directory")
    dir.create(args[3],recursive=TRUE,showWarnings=FALSE)
    object <- readRDS(args[2])
    features <- feature_annotation(object)
    if (args[1] == "features") {
        write.table(features,file.path(args[3],"turin_features.tsv"),sep="\t",quote=FALSE,row.names=FALSE,na="")
        return(invisible(NULL))
    }
    cells <- as.data.frame(attr(object, "colData", exact=TRUE))
    counts <- count_assay(object)
    if (ncol(counts) != nrow(cells) || nrow(counts) != nrow(features)) stop("Mismatched source axes")
    if (!is.null(colnames(counts)) && !identical(colnames(counts),rownames(cells))) stop("Cell order differs")
    if (!is.null(rownames(counts)) && !identical(rownames(counts),features$feature_id)) stop("Gene order differs")
    targets <- c("B2M","CHD7","GATA4","KMT2D","SMAD2")
    options(digits=17)
    for (state in c("hiPSC","hiPSC primed")) {
        primary <- state == "hiPSC"
        prefix <- file.path(args[3],if (primary) "turin" else "turin_primed")
        cohort <- cohort_effects(counts, features, cells, state, if (primary) "exp5" else "exp7", targets)
        if (!ncol(cohort$effects)) stop("No supported target and control groups")
        gz <- gzfile(paste0(prefix,"_effects.tsv.gz"),"wt")
        write.table(data.frame(symbol=rownames(cohort$effects),cohort$effects,check.names=FALSE),gz,
                    sep="\t",row.names=FALSE,quote=FALSE)
        close(gz)
        write.table(cohort$coverage,paste0(prefix,"_coverage.tsv"),sep="\t",quote=FALSE,row.names=FALSE)
    }
}

if (sys.nframe() == 0L) run_turin(commandArgs(trailingOnly=TRUE))
