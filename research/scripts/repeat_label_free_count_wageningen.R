# Reproduce the original THP1 Hoechst segmentation before the paper's synthetic table padding.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 4) {
  stop("Expected author source, directory of eligible Hoechst files, output directory and input suffix")
}
source_dir <- args[1]
images_dir <- args[2]
output_dir <- args[3]
suffix <- args[4]
if (!suffix %in% c(".calibration.tif", ".released.tif")) stop("Unexpected stage suffix")
suppressPackageStartupMessages(library(EBImage))
suppressPackageStartupMessages(library(magrittr))
suppressPackageStartupMessages(library(imager))
suppressPackageStartupMessages(library(imagerExtra))
source(file.path(source_dir, "R", "cropping.R"))
source(file.path(source_dir, "R", "get_nuclei.R"))
dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)
files <- list.files(images_dir, full.names = TRUE)
files <- files[endsWith(files, suffix)]
if (!length(files)) stop("No declared eligible fields")
for (filename in files) {
  field <- substr(basename(filename), 1, nchar(basename(filename)) - nchar(suffix))
  destination <- file.path(output_dir, paste0(field, ".json"))
  if (file.exists(destination)) next
  # ThresholdML may randomize k-means initialization. Each field receives a fixed seed.
  set.seed(sum(utf8ToInt(field) * seq_along(utf8ToInt(field))) + 47000L)
  img <- percentage_crop(EBImage::readImage(filename))
  seeds <- get_nuclei_fancy_2(img, filename, ws_tol = 0.1, my_clean = 2)[[1]]
  labels <- sort(unique(as.integer(seeds)))
  count <- sum(labels > 0)
  # The figure's feature-table helper replaces fields carrying <10 labels with 10 dummy coordinates.
  # Only real positive labels are counted here. The tabulation floor is retained for comparison.
  record <- list(field = field, count = count, author_table_rows = max(10L, count),
                 roi = as.integer(dim(img)), source_file = basename(filename),
                 packages = lapply(c("EBImage", "imager", "imagerExtra", "magick"),
                                   function(pkg) paste(pkg, as.character(packageVersion(pkg)))))
  jsonlite::write_json(record, destination, auto_unbox = TRUE, pretty = TRUE)
  cat(field, count, "\n")
}
