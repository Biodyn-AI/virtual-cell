# Independently rebuild eligible groups from the deposited cell metadata file and
# count raw positives on named barcodes, without using the primary group extractor.
suppressPackageStartupMessages(library(SingleCellExperiment))
source('scripts/competitive_turin_counts.R')
args <- commandArgs(trailingOnly=TRUE)
object <- readRDS(args[1])
matrix <- count_assay(object)
symbols <- feature_annotation(object)$symbol
barcodes <- rownames(as.data.frame(attr(object,'colData',exact=TRUE)))
annotation <- read.delim(args[2],row.names=1L,check.names=FALSE)
stopifnot(!anyDuplicated(rownames(annotation)),!anyDuplicated(barcodes),setequal(barcodes,rownames(annotation)))
labels <- c(B2M='B2M',CHD7='CHD7',GATA4='GATA4',KMT2D='KMT2D','NKX2.5'='NKX2-5',SMAD2='SMAD2')
control <- read.delim(args[3],stringsAsFactors=FALSE)
treated <- read.delim(args[4],stringsAsFactors=FALSE)
checks <- 0L
for (state in c('hiPSC','hiPSC primed')) {
    experiment <- if(state=='hiPSC') 'exp5' else 'exp7'
    cohort <- annotation[which(annotation$DD=='D0' & annotation$sample_ID==state &
                               annotation$experiment==experiment & annotation$nUMI>0),,drop=FALSE]
    for (batch in unique(cohort$batch)) for (label in names(labels)) {
        nt <- rownames(cohort)[which(cohort$batch==batch & cohort$shRNA_gene=='SCR')]
        target <- rownames(cohort)[which(cohort$batch==batch & cohort$shRNA_gene==label)]
        if(min(length(nt),length(target))<15L) next
        gene <- labels[[label]]
        for (mode in c('control','treated')) {
            bank <- if(mode=='control') control else treated
            target_barcodes <- if(mode=='control') nt else target
            row <- which(symbols==gene)
            stopifnot(length(row)==1L)
            direct <- as.numeric(matrix[row,match(target_barcodes,barcodes),drop=FALSE])
            observed <- bank[bank$state==state & bank$batch==batch & bank$target==gene,,drop=FALSE]
            stopifnot(sum(observed$cells)==length(direct),sum(observed$cells[observed$umi>0])==sum(direct>0),
                      sum(observed$cells[observed$umi==0])==sum(direct==0),
                      sum(observed$umi*observed$cells)==sum(direct))
            checks <- checks+1L
        }
    }
}
stopifnot(checks==24L)
cat('Author barcode metadata reproduced positive cells, zeros, UMI totals and eligible groups for all 24 histograms.\n')
