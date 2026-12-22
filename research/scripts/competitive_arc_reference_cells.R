# Reconstruct intervention means from the archived RNA counts and original cell assignments.
# Matrix supplies sparse linear algebra. No Seurat model fitting or expression-based outcome filter is used.
suppressPackageStartupMessages(library(Matrix))
args <- commandArgs(TRUE)
stopifnot(length(args)==3L)
input <- args[1]; state <- args[2]; output <- args[3]
targets <- c("ETV4","FOXH1","PRDM14","SALL4","SOX2","ZBTB39","ZNF286A","ZNF92")
env <- new.env(parent=baseenv())
con <- pipe(paste("gzip -dc",shQuote(input),"| gzip -dc"),"rb")
keys <- load(con,envir=env)
close(con)
stopifnot(length(keys)==1L)
obj <- get(keys[1],envir=env)
rna <- attr(obj,"assays")$RNA
counts <- attr(rna,"layers")$counts
stopifnot(inherits(counts,"dgCMatrix"))
# Seurat v5 separately stores logical membership maps for each matrix layer.
members <- function(map) {
    dims <- attr(map,"dim"); labels <- attr(map,"dimnames")
    # LogMap extends a native logical matrix; removing its attributes avoids
    # invoking optional Seurat display or coercion methods during archival replay.
    attributes(map) <- NULL
    stopifnot(typeof(map)=="logical", length(map)==prod(dims))
    mask <- matrix(map,nrow=dims[1],dimnames=labels)
    labels[[1]][mask[,"counts"]]
}
genes <- members(attr(rna,"features")); cells <- members(attr(rna,"cells"))
stopifnot(length(genes)==nrow(counts),length(cells)==ncol(counts),!anyDuplicated(cells))
metadata <- attr(obj,"meta.data")[cells,,drop=FALSE]
stopifnot(all(rownames(metadata)==cells))
target <- as.character(metadata$target)
batch <- as.character(metadata$orig.ident)
stopifnot(!anyNA(target), !anyNA(batch),length(unique(batch))==2L)
total <- Matrix::colSums(counts)
stopifnot(all(total>0),all(counts@x>=0),all(counts@x==floor(counts@x)))
median_total <- stats::median(total)
counts@x <- log1p(counts@x/rep(total/median_total,diff(counts@p)))
counts_info <- data.frame()
for (sample in c("pooled",sort(unique(batch)))) {
    keep <- if (sample=="pooled") rep(TRUE,length(batch)) else batch==sample
    means <- matrix(NA_real_,nrow=length(genes),ncol=length(targets)+1)
    groups <- c("CTRL",targets)
    for (i in seq_along(groups)) {
        selected <- which(keep & target==groups[i])
        counts_info <- rbind(counts_info,data.frame(state=state,sample=sample,target=groups[i],
                            n=length(selected),median_total=median_total,total_cells=length(batch)))
        if (length(selected)>0) means[,i] <- Matrix::rowMeans(counts[,selected,drop=FALSE])
    }
    stopifnot(all(is.finite(means[,1])))
    frame <- as.data.frame(means);names(frame)<-groups
    dest <- gzfile(file.path(output,paste0(state,"_",sample,".tsv.gz")),"wt")
    utils::write.table(cbind(gene=genes,frame),dest,sep="\t",quote=FALSE,row.names=FALSE)
    close(dest)
}
utils::write.table(counts_info,file.path(output,paste0(state,"_counts.tsv")),sep="\t",quote=FALSE,row.names=FALSE)
