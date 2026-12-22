source('scripts/competitive_turin_direct30_counts.R')
counts <- Matrix::Matrix(matrix(c(1,2,0, 0,2,0, 1,2,0, 0,3,1, 5,0,0),nrow=3),sparse=TRUE)
features <- data.frame(symbol=c('GATA4','HOUSE','CHD7'),unique_symbol=TRUE)
cells <- data.frame(DD='D0',sample_ID='hiPSC',experiment='exp5',batch=c('a','a','a','a','b'),shRNA_gene=c('SCR','SCR','GATA4','GATA4','GATA4'))
controls <- direct_histograms(counts,features,cells,'hiPSC','exp5',c(GATA4='GATA4'),'controls',2)
observed <- direct_histograms(counts,features,cells,'hiPSC','exp5',c(GATA4='GATA4'),'treated',2)
stopifnot(nrow(controls)==2,identical(as.integer(controls$cells),c(1L,1L)),nrow(observed)==2,
          all(controls$n_control==2),all(observed$n_target==2),all(observed$batch=='a'))
cat('Matched-batch sparse fixture passed.\n')
