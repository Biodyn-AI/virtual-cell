"""Small synthetic GO vocabularies and artificial protein accessions only."""
import io

import numpy as np
import pytest

from scripts import systems_gene_program_map as ref


def term(i,parents=(),links=(),name='process'):
    return (f'[Term]\nid: GO:{i:07d}\nname: {name}\nnamespace: biological_process\n'
            +''.join(f'is_a: GO:{k:07d} ! parent\n' for k in parents)
            +''.join(f'relationship: {kind} GO:{k:07d} ! target\n' for kind,k in links)+'\n')


OBO = ('format-version: 1.2\ndata-version: releases/2026-07-26\n\n'+term(8150)
       +term(1,[8150])+term(2,[8150],[('positively_regulates',1)])
       +term(3,[2])+term(4,[8150],[('part_of',2)])
       +term(5,[8150],[('negatively_regulates',1)])
       +term(6,[8150],[('regulates',1)])
       +term(9607,[8150])+term(7,[9607])+term(8,[8150],[('regulates',7)]))
GAF = ('!gaf-version: 2.2\n!generated-by: UniProt\n'
       '!go-version: http://purl.obolibrary.org/obo/go/releases/2026-07-26/extensions/go-plus.ofn\n')


def record(i,k,rel='involved_in',evidence='IDA',name=None):
    return '\t'.join(['UniProtKB',f'P{i}',name or f'A{i}',rel,f'GO:{k:07d}','PMID:1',
                      evidence,'','P','label','','protein','taxon:9606','20260101','UniProt','',''])+'\n'


def mapped(text):
    graph = ref.Graph(OBO)
    lookup = {f'P{i}':(i-1,f'A{i}') for i in range(1,6)}
    direct,stats = ref.annotations(io.StringIO(GAF+text),graph,lookup)
    columns,matrices,conflicts = ref.build(graph,direct,5)
    ref.verify(graph,direct,columns,matrices)
    return columns,matrices,conflicts,stats


def test_membership_signed_roles_and_conflict():
    text = (record(1,3)*2+record(2,4)+record(3,5)+record(4,3)+record(4,5)+record(5,6))
    columns,m,conflicts,stats = mapped(text)
    assert columns==[f'GO:{j:07d}' for j in range(1,7)]
    assert m['direct'].nnz==6 and m['process'].nnz==9
    assert conflicts==1 and stats['repeated_positive']==1
    assert m['process'][:,0].nnz==0
    np.testing.assert_array_equal(m['regulation'].toarray()[:,0],[1,0,-1,0,0])
    assert m['regulation'].nnz==2
    assert m['process'][1,1]==1 and m['direct'][1,1]==0
    assert all(v.dtype==np.int8 and v.format=='csr' for v in m.values())


def test_exclusions_negative_ancestor_and_accounting():
    text = (record(1,3)+record(1,2,'NOT|involved_in')+record(1,4)+record(2,1)+record(7,1)
            +record(3,7)+record(3,8)+record(4,5,name='A5')+record(2,1,'acts_upstream_of')
            +record(5,2).replace('PMID:1','PMID:26464442')
            +record(5,3).replace('9606','9606|taxon:123')
            +record(3,5).replace('UniProt\t\t','UniProt\tcontext\t')
            +''.join(record(4,1,evidence=x) for x in ('IEA','IEP','HEP','IBA','ISS','ND')))
    _,m,conflicts,stats = mapped(text)
    assert m['direct'].nnz==1 and m['regulation'].nnz==conflicts==0
    assert stats['vetoed']==2 and stats['rows']==18 and sum(stats['status'].values())==18
    assert stats['status']['blocked']==2 and stats['status']['reference']==1


def test_unique_full_accession_and_agreeing_symbol():
    lines = ('symbol\thgnc_id\tstatus\tlocus_group\tuniprot_ids\n'
             'A\tHGNC:1\tApproved\tprotein-coding gene\tP1|P2\n'
             'B\tHGNC:2\tApproved\tprotein-coding gene\tP2|P3\n')
    assert ref.proteins(io.StringIO(lines),['A','B'])=={'P1':(0,'A'),'P3':(1,'B')}
    with pytest.raises(ValueError):
        ref.proteins(io.StringIO(lines),['B','A'])


@pytest.mark.parametrize('bad',[OBO.replace('2026-07-26','2026-07-01'),OBO+term(1),
                                OBO+term(44,[44]),OBO+term(88,[77])])
def test_bad_graph(bad):
    with pytest.raises(ValueError):
        ref.Graph(bad)


def test_wrong_release_width_and_modified_sign():
    graph = ref.Graph(OBO)
    for wrong in [GAF.replace('2026-07-26','2026-08-26')+record(1,3),GAF+'short\n']:
        with pytest.raises(ValueError):
            ref.annotations(io.StringIO(wrong),graph,{'P1':(0,'A1')})
    direct = {(0,'GO:0000003')}
    cols,m,_ = ref.build(graph,direct,1)
    m['regulation'].data *= -1
    with pytest.raises(ValueError):
        ref.verify(graph,direct,cols,m)


def test_repeated_full_protein_id_in_form_field_is_not_an_isoform():
    repeated = record(1,3).rstrip('\n')+'UniProtKB:P1\n'
    isoform = record(2,3).rstrip('\n')+'UniProtKB:P2-1\n'
    different = record(3,3).rstrip('\n')+'UniProtKB:P4\n'
    _,m,_,stats = mapped(repeated+isoform+different)
    assert m['direct'].nnz==1 and m['regulation'][0,0]==1
    assert stats['status']['context_or_form']==2


def test_explicit_signed_target_equal_to_BP_root_is_omitted():
    graph = ref.Graph(OBO+term(45,[8150],[('positively_regulates',8150)]))
    direct = {(0,'GO:0000045')}
    cols,m,conflicts = ref.build(graph,direct,1)
    assert cols==['GO:0000045'] and m['regulation'].nnz==conflicts==0
    ref.verify(graph,direct,cols,m)
