# Verify test targets against the original R workspace, without using the Python landmark parser.
args <- commandArgs(trailingOnly=TRUE)
e <- new.env()
load(args[1], envir=e)
measurements <- as.data.frame(e$dat)
group <- c("Lab","Person","Experiment","Technical_replicate","Condition","Cell_id","Timepoint")
id <- function(tbl) do.call(paste,c(lapply(tbl[,group],as.character),sep="/"))
reference_ids <- id(measurements)
stopifnot(!anyDuplicated(reference_ids))
forecasts <- read.csv(args[2])
for (column in c("Lab","Person","Experiment","Cell_id","Timepoint")) forecasts[[column]] <- as.integer(forecasts[[column]])
origin <- match(id(forecasts),reference_ids)
stopifnot(!anyNA(origin))
eligible <- rep(TRUE,nrow(forecasts))
for (step in 1:3) {
  forecasts$Timepoint <- forecasts$Timepoint+1
  end <- match(id(forecasts),reference_ids)
  eligible <- eligible & !is.na(end)
}
cols <- if (args[4]=="nucleus") c("Nuc_Center_X","Nuc_Center_Y") else c("Cells_Center_X","Cells_Center_Y")
truth <- measurements[end,cols]-measurements[origin,cols]
truth[!eligible,] <- NA
present <- is.finite(truth[,1]) & is.finite(truth[,2])
stopifnot(identical(is.finite(forecasts$observed_x),present),
          max(abs(forecasts$observed_x[present]-truth[present,1])) < 1e-10,
          max(abs(forecasts$observed_y[present]-truth[present,2])) < 1e-10)
entry <- forecasts[present,group]
entry$error <- sqrt((forecasts$pred_x[present]-truth[present,1])^2+(forecasts$pred_y[present]-truth[present,2])^2)
for (levels in list(c("Lab","Person","Experiment","Condition","Technical_replicate"),
                    c("Lab","Person","Experiment","Condition"),c("Lab","Person","Experiment"),"Lab")) {
  entry <- aggregate(entry$error,entry[,levels,drop=FALSE],mean)
  names(entry)[ncol(entry)] <- "error"
}
write.csv(entry,args[3],row.names=FALSE)
