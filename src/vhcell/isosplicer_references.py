"""Exact reference-coordinate checks, without inference of RNA/protein births."""
import re


def splice_genomic(sequence,region_start,exons,strand):
    if strand!='+' or not sequence or set(sequence)-set('ACGT'):
        raise ValueError('This audited source context requires unambiguous plus-strand DNA')
    pieces=[];previous=region_start
    for start,end in exons:
        if not region_start<=start<end<=region_start+len(sequence) or start<previous:
            raise ValueError('Ordered nonoverlapping in-region half-open exons required')
        pieces.append(sequence[start-region_start:end-region_start]);previous=end
    if not pieces:raise ValueError('Nonempty exon chain required')
    return ''.join(pieces)


def transcript_paths(rows,topology,gene_id):
    genes=[row for row in rows if row['Feature']=='gene']
    if len(genes)!=1:raise ValueError('One exact source gene interval required')
    gene=genes[0];start,end=gene['Start'],gene['End']
    if gene['Strand']!='+' or end-start!=topology['gene_length_nt']:
        raise ValueError('Source strand/span context differs')
    transcripts={}
    for row in rows:
        if row['Feature']=='exon':
            if row['Chromosome']!=gene['Chromosome'] or row['Strand']!='+':raise ValueError('Mixed transcript context')
            transcripts.setdefault(row['transcript_id'],[]).append(row)
    result={}
    for accession,exons in sorted(transcripts.items()):
        exons=sorted(exons,key=lambda row:int(row['exon_number']))
        if [int(row['exon_number']) for row in exons]!=list(range(1,len(exons)+1)):
            raise ValueError('Complete distinct exon numbering required')
        intervals=[(row['Start'],row['End']) for row in exons]
        if intervals[0][0]!=start or intervals[-1][1]!=end:
            raise ValueError('Both exact source transcript boundaries must be represented')
        path=[]
        for left,right in zip(intervals,intervals[1:]):
            donor,acceptor=left[1]-start,right[0]-start
            if not donor<acceptor:raise ValueError('Nonoverlapping forward splice boundaries required')
            try:
                pair=[topology['site_labels'][topology['site_indices']['5P'][str(donor)]],
                      topology['site_labels'][topology['site_indices']['3P'][str(acceptor)]]]
            except KeyError as error:raise ValueError('Exon boundary is not an accepted source splice site') from error
            if pair not in topology['allowed_splice_pairs']:raise ValueError('Unmodeled source splice pair')
            path+=pair
        species='m_'+gene_id+'_'+''.join(path)
        if species not in topology['defined_species']:raise ValueError('Annotated path not represented by source counter')
        result[accession]={'exons_0based_halfopen':intervals,'source_splice_path':path,'source_species':species,
                          'spliced_length':sum(b-a for a,b in intervals)}
    if set(row['source_species'] for row in result.values())!=set(topology['defined_species']):
        raise ValueError('Every source path must be accounted for by an annotated transcript')
    return {'gene_start_0based':start,'gene_end_exclusive':end,'chromosome':gene['Chromosome'],
            'strand':gene['Strand'],'transcripts':result}


def genbank_records(text):
    records={}
    for piece in text.split('\n//'):
        if not piece.strip():continue
        version=re.search(r'^VERSION\s+(\S+)',piece,re.M)
        length=re.search(r'^LOCUS\s+\S+\s+(\d+) bp',piece,re.M)
        if version is None or length is None or piece.count('\nORIGIN')!=1:
            raise ValueError('Complete single-origin versioned GenBank record required')
        sequence=re.sub(r'[\s0-9]','',piece.split('\nORIGIN')[1]).upper().replace('U','T')
        if len(sequence)!=int(length[1]) or not sequence or set(sequence)-set('ACGT'):
            raise ValueError('GenBank origin/alphabet/declared length mismatch')
        accession=version[1]
        if accession in records:raise ValueError('Duplicate accession/version')
        records[accession]={'sequence':sequence,'length':len(sequence),
            'CDS_locations':re.findall(r'^     CDS\s+([^\n]+)',piece,re.M),
            'protein_ids':re.findall(r'/protein_id="([^"]+)"',piece),
            'definition':re.search(r'^DEFINITION\s+([^\n]+)',piece,re.M)[1],
            'raw_record':piece}
    if not records:raise ValueError('No versioned GenBank records')
    return records
