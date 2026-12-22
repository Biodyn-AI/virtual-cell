# Export the manufacturer's PM/MM coordinates from the Bioconductor CDF environment.
arguments <- commandArgs(trailingOnly=TRUE)
stopifnot(length(arguments)==3L)
load(arguments[1])
probe_sets <- sort(ls(hgu133a2cdf))
stopifnot(length(probe_sets)==22277L, hgu133a2dim$NCOL==732L, hgu133a2dim$NROW==732L)
spf <- file(arguments[2], 'w')
pairs <- gzfile(arguments[3], 'wt')
writeLines(c('#%spf-format=2','#%chip_type=HG-U133A_2','#%num-cols=732','#%num-rows=732',
             '#%num-probesets=22277',
             'name\ttype\tnum_blocks\tblock_sizes\tblock_annotations\tnum_match\tnum_probes\tprobes'), spf)
writeLines('probeset_id\tpm_zero_based\tmm_zero_based',pairs)
for (probe_set in probe_sets) {
    coordinates <- hgu133a2cdf[[probe_set]]
    stopifnot(identical(colnames(coordinates),c('pm','mm')))
    # R's indices are one-based. APT's SPF row-major physical index starts at zero.
    pm <- coordinates[,'pm'] - 1L
    mm <- coordinates[,'mm'] - 1L
    stopifnot(all(pm>=0 & pm<732L*732L), all(mm>=0 & mm<732L*732L))
    writeLines(paste(probe_set,1,1,length(pm),0,1,length(pm),paste(pm,collapse=','),sep='\t'),spf)
    writeLines(paste(probe_set,paste(pm,collapse=','),paste(mm,collapse=','),sep='\t'),pairs)
}
close(spf)
close(pairs)
