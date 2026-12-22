# Export author-released source tables without loading PharmacoGx or fitting a response curve.
args <- commandArgs(TRUE)
folder <- args[1]
sites <- if (length(args) > 1) args[-1] else c("FIMM","GRAY")
for (site in sites) {
    object <- readRDS(file.path(folder,"source",paste0(site,".rds")))
    sensitivity <- attr(object,"sensitivity")
    curves <- sensitivity$raw
    info <- sensitivity$info
    stopifnot(identical(dimnames(curves)[[1]],row.names(info)))
    donors <- attr(object,"cell")
    drugs <- attr(object,"drug")
    write.table(donors,file.path(folder,"source",paste0(site,"_cells.tsv")),sep="\t",quote=FALSE,row.names=FALSE)
    write.table(drugs,file.path(folder,"source",paste0(site,"_drugs.tsv")),sep="\t",quote=FALSE,row.names=FALSE)
    d <- data.frame(id=row.names(info),cell=info$cellid,drug=info$drugid,curves[,,"Dose"],check.names=FALSE)
    write.table(d,file.path(folder,"source",paste0(site,"_concentrations.tsv")),sep="\t",quote=FALSE,row.names=FALSE)
    # Viabilities are kept in a separate raw file. The prepare stage reads only
    # allowed noncentral-dose test labels. The scoring stage checks the saved seals.
    y <- data.frame(id=row.names(info),curves[,,"Viability"],check.names=FALSE)
    write.table(y,file.path(folder,"source",paste0(site,"_viability.tsv")),sep="\t",quote=FALSE,row.names=FALSE)
}
