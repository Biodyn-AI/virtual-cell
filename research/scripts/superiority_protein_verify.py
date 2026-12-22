"""Independently replay the published-arm MAEs using the original measurement tables."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def matrix_loss(prediction,truth,scale):
    scaled_error=np.abs((prediction-truth)/scale)
    observed=np.isfinite(truth)
    assert np.isfinite(prediction).all() and (observed.sum(axis=1)>0).all()
    return float((np.nansum(scaled_error,axis=1)/observed.sum(axis=1)).mean())


def source_proteins(annotations,intensities,donors,targets):
    unique=annotations.drop_duplicates('Majority protein IDs',keep=False).set_index('ID')['Majority protein IDs']
    id_column=intensities.columns[0]
    intensities=intensities.dropna(how="all",subset=intensities.columns[1:])
    intensities=intensities.drop_duplicates(id_column,keep=False).set_index(id_column).reindex(unique.index)
    intensities.index=unique
    return intensities.reindex(index=targets,columns=donors).apply(pd.to_numeric,errors='coerce').T.to_numpy(dtype=float)


def verify(folder,old):
    sources=old/'source';out={};checks={}
    for component in ('rppa','tmt','external','gluc'):
        d=folder/component
        for name,value in json.loads((d/'seal.json').read_text()).items():
            with (d/name).open('rb') as stream: assert hashlib.file_digest(stream,'sha256').hexdigest()==value
    dia=pd.read_csv(sources/'procan8498.tsv',sep='\t',index_col=0)
    dia.columns=dia.columns.str.split(';').str[0]
    dia=dia.loc[:,~dia.columns.duplicated(keep=False)]
    rppa=pd.read_csv(folder/'source/CCLE_RPPA_20181003.csv',index_col=0)
    tmt=pd.read_csv(sources/'ccle.csv.gz').set_index('Uniprot_Acc')
    tmt=tmt.loc[~tmt.index.duplicated(keep=False)]
    meta=pd.read_csv(sources/'Model.csv').set_index('ModelID')
    line_map=pd.read_csv(sources/'procan-metadata.tsv',sep='\t').set_index('SIDM').Project_Identifier
    previous=pd.read_csv(old/'cohort.tsv',sep='\t').set_index('PatientID')
    current=pd.read_csv(folder/'rppa/cohort.tsv',sep='\t').set_index('PatientID')
    for mode,cohort in [('rppa',current),('tmt',previous)]:
        d=folder/mode;inp=np.load(d/'inputs.npz');p=np.load(d/'forecasts.npz');saved=np.load(d/'held.npz')
        hist=inp['history'];h=inp['donor'];target=inp['target']
        assert len(set(hist)|set(h)|set(inp['aux']))==len(hist)+len(h)+len(inp['aux'])
        if mode=='rppa':assert not set(h)&set(previous.index)
        projects=line_map.loc[meta.loc[cohort.loc[h].ModelID].SangerModelID].to_numpy()
        np.testing.assert_array_equal(projects,inp['project'])
        qrows=cohort.loc[h];trainrows=cohort.loc[hist]
        if mode=='rppa':
            raw_input=rppa.loc[meta.loc[qrows.ModelID].CCLEName,inp['pilot']].to_numpy()
        else:
            raw_input=tmt.loc[inp['pilot'],qrows.CCLEName+'_'+qrows.Batch].T.to_numpy()
            assert set(qrows.Batch).isdisjoint(trainrows.Batch)
        np.testing.assert_allclose(raw_input,inp['xt'],atol=1e-10,equal_nan=True)
        history=dia.loc[line_map.loc[meta.loc[trainrows.ModelID].SangerModelID],target].to_numpy();raw=dia.loc[projects,target].to_numpy()
        np.testing.assert_allclose(raw,saved['y'],atol=1e-10,equal_nan=True)
        np.testing.assert_allclose(history,inp['y'],atol=1e-10,equal_nan=True)
        sd=np.nanstd(history,axis=0);reports=json.loads((d/'scores.json').read_text())['arms']
        for arm,report in reports.items():
            select=inp['panel']==arm
            errors={name:matrix_loss(p[name][select],raw[select],sd) for name in report['errors']}
            diff=max(abs(v-report['errors'][k]) for k,v in errors.items());assert diff<1e-10
            out[mode+'_'+arm]=dict(methods=len(errors),finite=int(np.isfinite(raw[select]).sum()),max_mae_delta=diff)
    wb=folder/'source/frejno_proteins.xlsx';external=np.load(folder/'external/inputs.npz');extcohort=pd.read_csv(folder/'external/cohort.tsv',sep='\t')
    np.testing.assert_array_equal(extcohort.PatientID,external['donor'])
    np.testing.assert_array_equal(meta.loc[extcohort.ModelID].PatientID,external['donor'])
    np.testing.assert_allclose(rppa.loc[extcohort.CCLEName,external['pilot']],external['xt'],atol=1e-10,equal_nan=True)
    assert not (set(external['history'])|set(external['aux']))&set(external['donor'])
    gluc=np.load(folder/'gluc/inputs.npz')
    families=[set(gluc[name]) for name in ('history','aux','history2','donor')]
    assert sum(map(len,families))==len(set.union(*families))
    frejno=json.loads((folder/'external/scores.json').read_text())['panels'];corrections=json.loads((folder/'external/correction_scores.json').read_text())
    for panel,digestion in [('NCI60','Trypsin'),('CRC65','Trypsin'),('NCI60','GluC')]:
        tag=panel+' '+digestion
        annotations=pd.read_excel(wb,sheet_name='Annotation '+tag,usecols=['ID','Majority protein IDs']);intensities=pd.read_excel(wb,sheet_name=tag)
        view=extcohort[extcohort.panel==panel];raw=source_proteins(annotations,intensities,view.original.to_list(),external['target']);cal=view.calibration.to_numpy()
        valid=np.isfinite(raw[cal]).sum(axis=0)>=4
        sd=np.maximum(.1,np.nanstd(raw[cal][:,valid],axis=0)); truth=raw[~cal][:,valid]
        if digestion=='Trypsin':
            received=np.load(folder/'external/held.npz')['y'][external['panel']==panel]
            head=np.load(folder/'external'/(panel+'_calibrated.npz'));extended=np.load(folder/'external'/(panel+'_corrections.npz'))
            expected=corrections[panel]['mae'];base=frejno[panel]['standardized_mae']
            for k,v in base.items():assert abs(expected[k]-v)<1e-12
        else:
            received=np.load(folder/'gluc/held.npz')['y'];head=np.load(folder/'gluc/calibrated.npz');extended={};expected=json.loads((folder/'gluc/scores.json').read_text())['mae']
        np.testing.assert_allclose(raw,received,atol=1e-10,equal_nan=True)
        np.testing.assert_array_equal(head['targets'],external['target'][valid]);np.testing.assert_array_equal(head['original'],view.original.to_numpy()[~cal])
        np.testing.assert_allclose(head['scale'],sd,atol=1e-10);np.testing.assert_allclose(head['truth'],truth,atol=1e-10,equal_nan=True)
        errors={name:matrix_loss(extended[name] if name in extended else head[name],truth,sd) for name in expected}
        diff=max(abs(v-expected[k]) for k,v in errors.items());assert diff<1e-10
        out[tag]=dict(methods=len(errors),finite=int(np.isfinite(truth).sum()),max_mae_delta=diff)
    if (folder/'shi/scores.json').exists():
        d=folder/'shi';a=np.load(d/'inputs.npz');co=pd.read_csv(d/'cohort.tsv',sep='\t');fore=np.load(d/'calibrated.npz');report=json.loads((d/'scores.json').read_text())
        for filename,digest in json.loads((d/'seal.json').read_text()).items():
            with (d/filename).open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==digest
        np.testing.assert_array_equal(co.PatientID,meta.loc[co.ModelID].PatientID)
        np.testing.assert_array_equal(co.PatientID,a['donor']);np.testing.assert_array_equal(a['new'],co.new_to_project)
        np.testing.assert_allclose(rppa.loc[co.CCLEName,a['pilot']],a['xt'][len(a['h2']):],atol=1e-10)
        groups=[set(a[k]) for k in ('history','aux','h2','donor')];assert len(set.union(*groups))==sum(map(len,groups))
        assert not any(a['cal']&a['new'])
        sheet=pd.read_excel(folder/'eligibility/shi_proteins.xlsx',sheet_name='Total proteins',index_col=0)
        sheet=sheet.loc[~sheet.index.duplicated(keep=False)]
        for column in sheet:
            vals=sheet[column].to_numpy(dtype=float);finite=vals[np.isfinite(vals)]
            if len(finite):
                low=np.min(finite);freq=np.count_nonzero(finite==low)
                if freq>=max(20,.01*len(finite)):sheet.loc[sheet[column]==low,column]=np.nan
        sheet=sheet.reindex(a['target']);names=sheet.columns.str.rsplit('_',n=1).str[0]
        native=sheet.to_numpy(dtype=float);scale_check=np.nanmedian(native[:,np.isin(names,a['original'][a['cal']])])>1000
        assert scale_check==report['linear_log_transformed']
        if scale_check:
            with np.errstate(divide='ignore',invalid='ignore'):native=np.where(native>0,np.log2(native),np.nan)
        native=pd.DataFrame(native.T,index=names,columns=sheet.index).groupby(level=0).median().loc[a['original']]
        y=native.to_numpy();cal=a['cal'];valid=np.isfinite(y[cal]).sum(0)>=4
        raw=y[~cal][:,valid];scale=np.maximum(.1,np.nanstd(y[cal][:,valid],axis=0))
        np.testing.assert_allclose(raw,fore['truth'],equal_nan=True,atol=1e-10);np.testing.assert_allclose(scale,fore['scale'],atol=1e-10)
        for arm,sub in [('all',np.ones(len(raw),bool)),('new_families',a['new'][~cal]),('known_families',~a['new'][~cal])]:
            errors=report['arms'][arm]['mae'];delta=max(abs(matrix_loss(fore[k][sub],raw[sub],scale)-v) for k,v in errors.items());assert delta<1e-10
            out['Shi '+arm]=dict(methods=len(errors),finite=int(np.isfinite(raw[sub]).sum()),max_mae_delta=delta)
        for name in ('shi_cells.xlsx','shi_proteins.xlsx'):
            with (folder/'eligibility'/name).open('rb') as stream:checks[name]=hashlib.file_digest(stream,'sha256').hexdigest()
    for source in [sources/'Model.csv',sources/'procan8498.tsv',sources/'procan-metadata.tsv',sources/'ccle.csv.gz',
                   *[folder/'source'/f for f in ('CCLE_RPPA_20181003.csv','CCLE_RPPA_Ab_info_20181226.csv','frejno_proteins.xlsx','frejno_models.xlsx','uniprot_human.tsv')]]:
        with source.open('rb') as stream:checks[source.name]=hashlib.file_digest(stream,'sha256').hexdigest()
    receipt=dict(arms=out,source_sha256=checks,forecast_seals=5 if (folder/'shi/scores.json').exists() else 4,gluc_disjoint_donor_counts=list(map(len,families)))
    (folder/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(out,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('folder',type=Path);parser.add_argument('old',type=Path)
    args=parser.parse_args();verify(args.folder,args.old)
