source("scripts/ucla_npc_guides.R")
g <- data.frame(cell=c("one","two","two","three","three","four", "five"),
                barcode=c("a","a","off","a","off","off","c"), umi_count=c(10,10,10,10,9,20,11))
w <- data.frame(Gene=c("TCF7L2","NTC3"), gRNA=c("a","c"))
assigned <- assign_guides(g,w)
stopifnot(identical(assigned$cell,c("one","three","five")))
stopifnot(identical(assigned$target,c("TCF7L2","TCF7L2","control")))
