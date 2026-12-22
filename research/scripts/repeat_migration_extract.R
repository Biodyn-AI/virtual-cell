# Retain measured per-frame geometry. Dynamic variables in the publication can
# use a temporal window, so they never enter the forecasting table.
args <- commandArgs(trailingOnly = TRUE)
source_env <- new.env()
load(args[1], envir = source_env)
tracks <- as.data.frame(source_env$dat)
keep <- c("Lab","Person","Experiment","Technical_replicate","Condition","Folder",
          "Cell_id","Timepoint","Cells_Center_X","Cells_Center_Y","Nuc_Center_X",
          "Nuc_Center_Y","Cells_Area","Nuc_Area","Cells_Eccentricity",
          "Cells_Solidity","Cells_Perimeter","Nuc_Perimeter")
stopifnot(all(keep %in% names(tracks)))
for (site in levels(as.factor(tracks$Lab))) {
    path <- file.path(args[2],paste0("geometry_lab",site,".tsv.gz"))
    con <- gzfile(path, "wt")
    write.table(tracks[as.character(tracks$Lab)==site,keep], con, quote=FALSE,
                sep="\t",row.names=FALSE, na="NA")
    close(con)
}
