# Summarize original RNA UMI counts from the authors' CHOOSE Seurat object.
# Base R can read the preserved S4 slots, and Matrix supplies sparse arithmetic.
args <- commandArgs(trailingOnly=TRUE)
if (length(args)!=3) stop("Usage: Rscript neural_transfer_v2_choose_observe.R SOURCE.rds DIRECTORY {inspect|aggregate}")
suppressPackageStartupMessages(library(Matrix))
path <- args[1]; out <- args[2]
if (file.info(path)$size!=5087149912) stop("Expected the complete CHOOSE Modules object")
object <- readRDS(path)
assays <- attr(object, "assays")
metadata <- attr(object, "meta.data")
raw <- attr(assays[["RNA"]], "counts")
stopifnot(inherits(raw, "dgCMatrix"), identical(colnames(raw), rownames(metadata)))
if (args[3]=="inspect") {
    writeLines(rownames(raw), file.path(out, "raw-rna-genes.txt"))
    cat("assays", names(assays), "\n")
    cat("metadata", names(metadata), "\n")
    # Export author annotations and guide assignments independently of expression.
    take <- grep("grna|guide|cas9|lineage|celltype|batch|library|tomato|perturb|sort|orig.ident|induc|group",
                 names(metadata),ignore.case=TRUE)
    m <- data.frame(barcode=rownames(metadata), metadata[,take,drop=FALSE], check.names=FALSE)
    for (name in names(assays)[grepl("guide", names(assays),ignore.case=TRUE)]) {
        for (slot in c("counts","data")) {
            assignment <- attr(assays[[name]],slot)
            if (!inherits(assignment,"dgCMatrix") || !identical(colnames(assignment),rownames(metadata))) next
            # A single assigned biological target is eligible. Within-target guide
            # pairs appear as one design label in the authors' assignment assay.
            ns <- diff(assignment@p); labels <- rep("",length(ns))
            one <- which(ns==1L)
            if (length(one)>0) {
                jj <- assignment@p[one]+1L
                labels[one] <- ifelse(assignment@x[jj]>0,rownames(assignment)[assignment@i[jj]+1L],"")
            }
            labels[ns>1L] <- "__multiple__"
            m[[paste(name,slot,sep="_")]] <- labels
        }
    }
    write.table(m,file.path(out,"cell-annotations.tsv"),sep="\t",row.names=FALSE,quote=FALSE)
    quit(save="no")
}
if (args[3]!="aggregate") stop("Unknown requested operation")
plan <- read.delim(file.path(out,"selected-cells.tsv"),stringsAsFactors=FALSE,check.names=FALSE)
stopifnot(!anyDuplicated(plan$barcode), nrow(plan)>0)
genes <- readLines(file.path(out,"selected-genes.txt"))
cols <- match(plan$barcode,colnames(raw)); rows <- match(genes,rownames(raw))
stopifnot(!anyNA(cols),!anyNA(rows),!anyDuplicated(genes))
x <- raw[,cols,drop=FALSE]
stopifnot(all(is.finite(x@x)),all(x@x>=0),all(x@x==floor(x@x)))
total <- Matrix::colSums(x)
stopifnot(all(total>0))
x@x <- log1p(x@x * rep.int(53912/total,diff(x@p)))
codes <- as.integer(plan$group)
stopifnot(identical(sort(unique(codes)),seq_len(max(codes))))
indicator <- sparseMatrix(i=seq_along(codes),j=codes,x=1)
members <- tabulate(codes,nbins=max(codes))
profiles <- sweep(as.matrix((x[rows,,drop=FALSE] %*% indicator)),2,members,"/")
writeBin(as.double(profiles),file.path(out,"stratum-means.f64"),size=8,endian="little")
writeLines(as.character(members),file.path(out,"stratum-sizes.txt"))
