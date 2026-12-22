from io import StringIO

from repeat_turnover_accession_audit import cross_reference, curated_index, resolve


def test_merged_accessions_are_restored_and_split_accessions_remain_ambiguous():
    definitions=StringIO(
        'ID   ONE_HUMAN Reviewed;\nAC   Q11111; OLD1; SPLIT;\nGN   Name=AAA; Synonyms=ALIAS;\n'
        'CC         IsoId=Q11111-2; Sequence=VSP_1;\n//\n'
        'ID   TWO_HUMAN Reviewed;\nAC   Q22222; SPLIT;\nGN   Name=BBB;\n//\n'
        'ID   THREE_HUMAN Reviewed;\nAC   P33333;\nGN   Name=CCC;\nGN   and\nGN   Name=DDD;\n//\n'
        'ID   FOUR_HUMAN Reviewed;\nAC   P44444;\nGN   ORFNames=ORF4, X0004;\n//\n')
    index=curated_index(definitions)
    genes={'AAA','BBB','CCC','DDD'}
    assert resolve('OLD1;Q11111-2','ALIAS',index,genes)==('AAA',True,True,'supported')
    assert resolve('Q11111-9;UNKNOWN','AAA',index,genes)==('AAA',False,False,'supported')
    assert resolve('OLD1;SPLIT','AAA',index,genes)[3]=='multiple_curated_loci'
    assert resolve('P33333','CCC',index,genes)[3]=='multiple_curated_loci'
    assert resolve('Q22222','ALIAS',index,genes)[3]=='conflicting_source_symbol'
    assert resolve('UNKNOWN','AAA',index,genes)[3]=='no_curated_accession'
    assert resolve('P44444','X0004',index,genes|{'ORF4'})==('ORF4',True,True,'supported')
    assert resolve('Q11111',15.0,index,genes)==('AAA',True,True,'supported')


def test_unreviewed_proteins_need_an_agreeing_stable_cross_reference():
    symbols={'OLD_A':{'AAA'},'BBB':{'BBB'}}
    authoritative={'GeneID:11':{'AAA'},'HGNC:22':{'BBB'},'ENST0001':{'AAA'}}
    assert cross_reference(['u','OLD_A','','11;','ENST0001.3;'],authoritative,symbols)==({'AAA'},'agreeing_stable_id')
    assert cross_reference(['u','OLD_A','','',''],authoritative,symbols)==(set(),'no_stable_id')
    assert cross_reference(['u','BBB','','11;',''],authoritative,symbols)==({'AAA','BBB'},'symbol_conflict')
    assert cross_reference(['u','','HGNC:22;','11;',''],authoritative,symbols)==({'AAA','BBB'},'multiple_loci')
    assert cross_reference(['u','OLD_A','','11;99;',''],authoritative,symbols)==(set(),'unresolved_stable_id')
