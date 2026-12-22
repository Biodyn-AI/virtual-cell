# Export untreated Turin cells only. Library size uses all RNA features.
args <- commandArgs(trailingOnly=TRUE)
if (length(args)!=3) stop("Expected prior extraction script, original RDS, and output directory")
source(args[1])
object <- readRDS(args[2])
annotation <- feature_annotation(object)
metadata <- as.data.frame(attr(object,"colData",exact=TRUE))
original <- count_assay(object)
dir.create(args[3],recursive=TRUE,showWarnings=FALSE)
for (state in c("turin","turin_primed")) {
    primary <- state=="turin"
    selected <- which(metadata$DD=="D0" & metadata$batch=="n4" & metadata$shRNA_gene=="SCR" &
        metadata$sample_ID==(if (primary) "hiPSC" else "hiPSC primed") &
        metadata$experiment==(if (primary) "exp5" else "exp7"))
    controls <- original[,selected,drop=FALSE]
    depths <- Matrix::colSums(controls)
    positive <- depths>0
    cells <- controls[annotation$unique_symbol,positive,drop=FALSE] %*%
        Matrix::Diagonal(x=53912/depths[positive])
    cells@x <- log1p(cells@x)
    Matrix::writeMM(Matrix::t(cells),file.path(args[3],paste0(state,".mtx")))
    writeLines(annotation$symbol[annotation$unique_symbol],file.path(args[3],paste0(state,"-genes.txt")))
    cat(state,sum(positive),"control cells\n")
}
