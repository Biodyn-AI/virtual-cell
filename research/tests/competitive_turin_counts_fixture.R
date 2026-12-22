# Synthetic integer counts challenge full-library normalization before symbol filtering,
# exclusion of both ambiguous rows, batch matching, positive depths and weighted effects.
suppressWarnings(suppressPackageStartupMessages(library(SingleCellExperiment)))
source("scripts/competitive_turin_counts.R")
symbols <- c("G", "DUP", "DUP", "H", NA)
labels <- c("B2M","B2M","SCR","SCR","B2M","SCR","B2M","B2M","SCR","B2M")
batches <- c("n3","n3","n3","n3","n4","n4","noSCR","n3","n4","n3")
raw <- rbind(c(2,4,5,3,1,3,2,0,5,7),rep(1,10),rep(2,10),c(6,5,2,6,4,2,4,0,3,1),rep(4,10))
raw[,8] <- 0
meta <- DataFrame(DD=rep("D0",10), sample_ID=c(rep("hiPSC",8),"hiPSC primed","hiPSC primed"),
                  experiment=c(rep("exp5",8),"exp7","exp7"),batch=batches,shRNA_gene=labels)
obj <- SingleCellExperiment(assays=list(counts=Matrix::Matrix(raw,sparse=TRUE)),colData=meta,
                            rowData=DataFrame(gene_short_name=symbols))
rownames(obj) <- paste0("id",seq_along(symbols))
colnames(obj) <- paste0("c",seq_along(labels))
features <- feature_annotation(obj)
stopifnot(identical(features$symbol,symbols), identical(features$unique_symbol,c(TRUE,FALSE,FALSE,TRUE,FALSE)))
got <- cohort_effects(count_assay(obj),features,as.data.frame(colData(obj)),"hiPSC", "exp5","B2M",1L,100)
expected <- log1p(sweep(raw[,c(1:7,9:10)],2,colSums(raw[,c(1:7,9:10)]),"/")*100)
truth <- ((rowMeans(expected[,1:2])-rowMeans(expected[,3:4]))*2+expected[,5]-expected[,6])/3
stopifnot(identical(rownames(got$effects),c("G","H")), isTRUE(all.equal(as.numeric(got$effects[,1]),as.numeric(truth[c(1,4)]))),
          identical(got$coverage$target_cells,c(2L,1L,1L)), identical(got$coverage$control_cells,c(2L,1L,0L)),
          identical(got$coverage$eligible,c(TRUE,TRUE,FALSE)))
higher_min <- cohort_effects(count_assay(obj),features,as.data.frame(colData(obj)),"hiPSC","exp5","B2M",2L,100)
stopifnot(isTRUE(all.equal(as.numeric(higher_min$effects[,1]),as.numeric((rowMeans(expected[,1:2])-rowMeans(expected[,3:4]))[c(1,4)]))))
no_match <- cohort_effects(count_assay(obj),features,as.data.frame(colData(obj)),"hiPSC primed","exp7","B2M",1L,100)
stopifnot(ncol(no_match$effects)==0L)
cat("Synthetic Turin extraction passed.\n")
