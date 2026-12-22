# Fixed package state and unchanged model expressions from the public 2019 example.
# One process per receiving acquisition, cached across grid fits. Its nice level is
# set by the launcher. Each grid receives exactly the 15 measured viability inputs.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) %in% c(3,5))
folder <- normalizePath(args[1])
method <- normalizePath(args[2])
site <- args[3]
shard <- if (length(args) == 5) paste0(site, "-", args[4], "-", args[5]) else site
worker <- file.path(folder, "workers", shard)
dir.create(worker, recursive=TRUE, showWarnings=FALSE)
dir.create(file.path(folder,"predictions"), showWarnings=FALSE)
setwd(worker)
helpers <- file.path(worker,"HelpFunctions.R")
if (!file.exists(helpers)) file.copy(file.path(method,"HelpFunctions.R"),helpers)
source_file <- file.path(method,"DECREASEmodel.R")
instructions <- parse(source_file,keep.source=FALSE)
queries <- read.csv(gzfile(file.path(folder,paste0(site,"_query_grids.csv.gz"))), check.names=FALSE)
ids <- unique(queries$key)
if (length(args) == 5) ids <- ids[seq.int(as.integer(args[4]),as.integer(args[5]))]
source(file.path(method,"HelpFunctions.R"), local=.GlobalEnv)
packages <- c("scales","drc","reshape2","xgboost","parallel","openxlsx","dplyr",
              "NNLM","modeest","mlrMBO","caret","lhs","DiceKriging")
for (p in packages) stopifnot(requireNamespace(p,quietly=TRUE))
# The source calls set.seed(42) for each matrix. L'Ecuyer gives repeatable
# worker streams for the original parallel::mclapply schedule.
RNGkind("L'Ecuyer-CMRG")
for (id in ids) {
    dest <- file.path(folder,"predictions",paste0(id,".csv"))
    if (file.exists(dest)) next
    g <- queries[queries$key==id,,drop=FALSE]
    target <- which(g$is_target=="True" | g$is_target=="TRUE")
    stopifnot(length(target)==1,is.na(g$Response[target]),sum(is.na(g$Response))==1)
    saveRDS(g[,c("Conc1","Conc2","Response")],"annot.RDS")
    started <- proc.time()[["elapsed"]]
    frame <- new.env(parent=.GlobalEnv)
    out <- tryCatch({
        eval(instructions,envir=frame)
        cell <- which(frame$matr_Out$Conc1==g$Conc1[target] & frame$matr_Out$Conc2==g$Conc2[target])
        stopifnot(length(cell)==1)
        vals <- c(frame$finalpred_[cell],frame$cNMFpred[cell],frame$XGBoostpred[cell])
        stopifnot(all(is.finite(vals)))
        data.frame(status="ok",ensemble=vals[1],cnmf=vals[2],boost=vals[3])
    },error=function(e) data.frame(status=conditionMessage(e),ensemble=NA,cnmf=NA,boost=NA))
    out$seconds <- proc.time()[["elapsed"]]-started
    partial <- paste0(dest,".",Sys.getpid(),".partial")
    write.csv(out,partial,row.names=FALSE)
    if (file.exists(dest)) {
        previous <- read.csv(dest)
        same_fit <- identical(previous$status,out$status) &&
            isTRUE(all.equal(previous[,c("ensemble","cnmf","boost")],out[,c("ensemble","cnmf","boost")],tolerance=1e-10))
        if (!same_fit) stop("Two workers produced different values for a grid")
        unlink(partial)
    } else if (!file.rename(partial,dest)) stop("Unable to publish completed grid")
    cat(id,site,out$status,out$seconds,"\n",file=file.path(worker,"progress.log"),append=TRUE)
    gc(FALSE)
}
