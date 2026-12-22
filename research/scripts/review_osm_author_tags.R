# Execute the unmodified Figure 4 demultiplex function on the six original count rows.
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args) == 2)
source_dir <- args[1]
work_dir <- args[2]
library(magrittr)
source(file.path(source_dir, "source-demux.R"))
notebook <- readLines(file.path(source_dir, "scRNAseq_shHIF1A_Figure4.Rmd"))
start <- grep("^demultiplex<-function", notebook)
end <- min(which(seq_along(notebook) > start & notebook == "```"))
stopifnot(length(start) == 1)
eval(parse(text=notebook[start:(end-1)]))
counts <- read.delim(file.path(work_dir, "osm_tag_counts.tsv.gz"), row.names=1, check.names=FALSE)
mcf10a.data <- list("Antibody Capture"=t(as.matrix(counts)))
assigned <- demultiplex(mcf10a.data)
# The author function appends negatives after the third-round cells. Restore barcode order explicitly.
stopifnot(all(rownames(counts) %in% names(assigned)))
assigned <- assigned[match(rownames(counts), names(assigned))]
write.table(data.frame(barcode=names(assigned), tag=unname(assigned)),
            file=file.path(work_dir, "osm_author_tags.tsv"), sep="\t", quote=FALSE, row.names=FALSE)
