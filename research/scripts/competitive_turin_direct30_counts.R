# Read only the matched SCR histograms during forecast construction. The receiving
# target-gene histogram is extracted in a separate invocation after forecast sealing.
source('scripts/competitive_turin_counts.R')

direct_histograms <- function(counts, features, cells, state, experiment, labels, mode, minimum=15L) {
    if (!mode %in% c('controls','treated')) stop('Unknown count access mode')
    keys <- cells$DD == 'D0' & cells$sample_ID == state & cells$experiment == experiment &
        cells$shRNA_gene %in% c('SCR', names(labels))
    selected <- which(keys)
    # The sole treated-cell information used before sealing is assignment and positive
    # whole-library depth, matching the published Turin analysis.
    positive <- Matrix::colSums(counts[, selected, drop=FALSE]) > 0
    selected <- selected[positive]
    tables <- list()
    for (batch in sort(unique(cells$batch[selected]))) {
        in_batch <- selected[cells$batch[selected] == batch]
        control <- in_batch[cells$shRNA_gene[in_batch] == 'SCR']
        if (length(control) < minimum) next
        for (label in names(labels)) {
            target <- labels[[label]]
            gene_row <- which(features$symbol == target & features$unique_symbol)
            if (length(gene_row) != 1L) stop('Unmeasured or ambiguous registered target: ',target)
            treated <- in_batch[cells$shRNA_gene[in_batch] == label]
            if (length(treated) < minimum) next
            group <- if (mode == 'controls') control else treated
            sparse <- counts[gene_row, group, drop=FALSE]
            values <- as.numeric(sparse)
            if (any(!is.finite(values) | values < 0 | values != floor(values))) stop('Invalid raw UMI')
            frequencies <- tabulate(as.integer(values)+1L, nbins=max(values)+1L)
            # Verify the zero-including histogram against the original sparse row independently.
            if (sum(frequencies) != length(group) ||
                sum(frequencies[-1L]) != Matrix::rowSums(sparse > 0)[1L] ||
                sum((seq_along(frequencies)-1L)*frequencies) != Matrix::rowSums(sparse)[1L])
                stop('Histogram and raw sparse-detector totals differ')
            tables[[length(tables)+1L]] <- data.frame(state=state,batch=batch,target=target,
                n_target=length(treated),n_control=length(control),umi=seq_along(frequencies)-1L,cells=frequencies)
        }
    }
    if (!length(tables)) stop('No eligible target and control batches for ',state)
    do.call(rbind,tables)
}

if (sys.nframe() == 0L) {
    args <- commandArgs(trailingOnly=TRUE)
    if (length(args) != 3L) stop('Usage: mode original.rds output.tsv')
    object <- readRDS(args[2])
    counts <- count_assay(object)
    features <- feature_annotation(object)
    cells <- as.data.frame(attr(object,'colData',exact=TRUE))
    if (!identical(nrow(counts),nrow(features)) || !identical(ncol(counts),nrow(cells)) ||
        (!is.null(colnames(counts)) && !identical(colnames(counts),rownames(cells))) ||
        (!is.null(rownames(counts)) && !identical(rownames(counts),features$feature_id))) stop('Axis mismatch')
    labels <- c(B2M='B2M', CHD7='CHD7', GATA4='GATA4', KMT2D='KMT2D', 'NKX2.5'='NKX2-5', SMAD2='SMAD2')
    frames <- list(direct_histograms(counts,features,cells,'hiPSC','exp5',labels,args[1]),
                   direct_histograms(counts,features,cells,'hiPSC primed','exp7',labels,args[1]))
    write.table(do.call(rbind,frames),args[3],sep='\t',row.names=FALSE,quote=FALSE)
}
