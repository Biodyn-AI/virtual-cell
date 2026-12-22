# Run the authors' published nonlinear mixed-effects model on visible dose measurements.
args <- commandArgs(TRUE)
library(nlme)
source(args[1])
obs <- read.delim(args[2],stringsAsFactors=FALSE)
query <- read.delim(args[3],stringsAsFactors=FALSE)
if (length(args) == 5 && args[5] == "diagonal") {
  mode <- "diagonal"
  n <- fitModelNlmeData(obs,isLargeData=FALSE)
} else {
  n <- tryCatch(fitModelNlmeData(obs, isLargeData=TRUE), error=function(e) e)
  mode <- "correlated"
  if (inherits(n,"error")) {
    message("Published fallback after ",conditionMessage(n))
    n <- fitModelNlmeData(obs,isLargeData=FALSE)
    mode <- "diagonal"
  }
}
y <- as.numeric(predict(n,newdata=query,level=2))
if (length(y)!=nrow(query) || any(!is.finite(y))) stop("Invalid published-model forecasts")
write.table(data.frame(index=query$index,predicted=1-y,fit=mode),args[4],row.names=FALSE,quote=FALSE,sep="\t")
