# Execute the THP1 authors' brightfield grid, caching only reused image-processing intermediates.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3L) stop("Expected author code, original BF TIFF directory and output directory")
source_dir <- args[1]; images_dir <- args[2]; dest <- args[3]
suppressPackageStartupMessages({library(EBImage);library(imager);library(imagerExtra);library(magrittr);library(tibble);library(dplyr);library(tidyr);library(purrr);library(deldir);library(mclust)})
for (f in c("cropping.R","get_features.R","get_tesselation.R","iterating.R")) source(file.path(source_dir,"R",f))
files <- list.files(images_dir,pattern="_BF\\.tif$",full.names=TRUE)
if(length(args)>3L) files=files[grepl(paste0("_",args[4],"_EXP"),files)]
if(!length(files)) stop("No native BF source fields")
dir.create(dest,recursive=TRUE,showWarnings=FALSE)
for(filename in files){
  field <- sub(".*_([A-H][0-9]+)_EXP1_BF\\.tif$","\\1",filename)
  out <- file.path(dest,paste0(field,".json")); if(file.exists(out)) next
  name <- basename(filename); img <- percentage_crop(EBImage::readImage(filename)); dims <- dim(img)
  image <- imager::grayscale(imager::magick2cimg(magick::image_read(img)))
  measurements <- list()
  for(blur in 0:1){ im_blur <- imager::isoblur(image,blur)
    for(window in c(39,99,201)){ bw <- imagerExtra::ThresholdAdaptive(im_blur,k=.1,windowsize=window,range=c(0,1))
      for(cleaning in 0:2){ cleaned <- imager::as.pixset(imager::enorm(imager::imgradient(imager::clean(bw,cleaning),"xy")))
        for(growth in 0:2){ grown <- imager::grow(cleaned,growth)
          for(shrink in 3:6){
            args_id <- paste(blur,growth,shrink,window,cleaning,sep="_")
            set.seed(47000+sum(utf8ToInt(paste(field,args_id))*seq_along(utf8ToInt(paste(field,args_id)))))
            mask <- structure(imager::shrink(grown,shrink),original_filepath=name)
            # s.area in the author's filter is the count of pixels in each connected component.
            # Only rejected parameterizations skip the downstream Voronoi tessellation and clustering.
            labels <- as.integer(EBImage::bwlabel(EBImage::getFrame(EBImage::Image(mask),1)))
            areas <- tabulate(labels); areas <- areas[areas>0L]
            eligible <- length(areas)<10 || max(areas)<115.73
            row <- list(blur=blur,grow=growth,shrink=shrink,window=window,clean=cleaning,selected=eligible,components=length(areas))
            if(eligible){
              metrics <- tryCatch({
                features <- get_features_BF_for_mini(mask)
                tess <- do_tesselation(features,name,c(0,dims[1],0,dims[2]))
                list(max_area=max(tess$s.area),n=nrow(tess),G3=do_mclust(tess,my_G=3))
              },error=function(e) list(max_area=NA_real_,n=NA_real_,G3=NA_real_,native_error=conditionMessage(e)))
              if(is.finite(metrics$max_area) && metrics$max_area>=115.73) stop("Native filter and pixel-area shortcut disagree")
              row <- c(row,metrics)
            }
            measurements[[args_id]] <- row
          }
        }
      }
    }
  }
  stopifnot(length(measurements)==216L)
  tmp <- paste0(out,".pending");jsonlite::write_json(list(field=field,values=measurements),tmp,auto_unbox=TRUE,pretty=FALSE,digits=12,na="null");stopifnot(file.rename(tmp,out));cat(field,"\n")
}
