# Reconstruct the deposited single-guide calling rule before joining RNA cells.
# Off-design barcodes must participate in detecting multi-guide cells.
assign_guides <- function(barcodes, whitelist) {
    if (anyDuplicated(whitelist$gRNA) || anyNA(barcodes$umi_count) ||
        any(barcodes$umi_count < 0 | barcodes$umi_count != floor(barcodes$umi_count)))
        stop("Invalid deposited guide table")
    calls <- barcodes[barcodes$umi_count >= 10, c("cell", "barcode", "umi_count")]
    if (anyDuplicated(calls[c("cell", "barcode")])) stop("Repeated barcode in the same cell")
    single <- !duplicated(calls$cell) & !duplicated(calls$cell, fromLast=TRUE)
    calls <- calls[single & calls$barcode %in% whitelist$gRNA, ]
    calls$guide <- as.character(whitelist$Gene[match(calls$barcode, whitelist$gRNA)])
    calls$target <- ifelse(grepl("^(NTC|random)[0-9]+$", calls$guide), "control", calls$guide)
    calls
}

if (sys.nframe() == 0L) {
    args <- commandArgs(trailingOnly=TRUE)
    if (length(args) != 3L) stop("Usage: original-guide-counts.rds whitelist.txt.gz output.tsv")
    whitelist <- read.table(gzfile(args[2]), header=TRUE, stringsAsFactors=FALSE)
    calls <- assign_guides(readRDS(args[1]), whitelist)
    write.table(calls, args[3], sep="\t", row.names=FALSE, quote=FALSE)
}
