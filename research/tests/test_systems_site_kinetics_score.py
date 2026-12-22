"""Small direct checks for the study 660 endpoint, field and paired inference."""
import numpy as np
import pytest

from scripts import systems_site_kinetics_score as score


def assay():
    runs=np.array([[[1.,-2.],[3.,np.nan],[3.,4.]],[[5.,0.],[2.,4.],[1.,2.]]])
    totals=np.full_like(runs,.5)
    totals[1,2,1]=np.nan
    y=runs.mean(0)
    return dict(by_run=runs,total_by_run=totals,corrected=(runs-totals).mean(0),
                finite=np.isfinite(y),complete=np.isfinite(y).all(1),log2fc=y,
                total_policy=np.array(["site_free","all","all"]),site1=np.array([2,0,1]),
                site2=np.array([-1,-1,-1]),gene=np.array(["B","C","B"]),
                channel=np.array(["a","b","c"]),minutes=np.array([2,4]),
                prior_gene=np.array([True,False,False]),prior_time_target=np.zeros(3,bool))


def test_projection_has_no_baseline_or_activity_sign_and_uses_both_met_sites():
    a=assay()
    a["site2"][1]=1
    pred=np.arange(18,dtype=float).reshape(2,3,3)
    proj=score.project(a,np.array([0,2,4]),pred)
    np.testing.assert_array_equal(proj[:,0],pred[:,1:,2])
    np.testing.assert_array_equal(proj[:,1],pred[:,1:,:2].mean(2))
    with pytest.raises(ValueError):
        score.project(a,np.array([0,4,2]),pred)
    a["site2"][1]=-2
    with pytest.raises(ValueError):
        score.project(a,np.array([0,2,4]),pred)


def test_partial_pairs_prior_genes_and_total_correction_have_distinct_masks():
    a=assay()
    design={k:a[k] for k in ("channel","minutes","site1","site2","gene")}
    score.validate(a,design,2)
    panels=score.panels("Feng60",a,{"supported":np.ones(3,bool)})
    values,take,weighted=panels["main.direct"]
    assert not weighted and take.tolist()==[False,False,True]
    assert panels["all.direct"][1].tolist()==[True,False,True]
    assert panels["main.r1"][1].tolist()==take.tolist()
    assert panels["all.matched"][1].tolist()==[True,False,False]
    np.testing.assert_array_equal(panels["all.matched"][1],panels["all.corrected"][1])
    np.testing.assert_array_equal(panels["all.corrected"][0][0],[2.5,-1.5])
    assert not panels["main.corrected"][1].any()
    assert panels["main.equal"][2]
    a["corrected"][0,0]+=1
    with pytest.raises(ValueError):
        score.validate(a,design,2)


def test_catalytic_strata_require_modeled_sources_and_preserve_self_edges():
    g=dict(site=np.array([0,1,1,2]),operation=np.array([1,1,-1,1]),
           self_edge=np.array([False,True,True,False]),enzyme_node=np.array([-1,1,2,1]))
    a=dict(site1=np.arange(3),site2=np.array([-1,-1,-1]))
    strata=score.catalytic(a,g,np.array([1,-1,-1,1]))
    assert strata["supported"].tolist()==[False,False,True]
    assert strata["contrary"].tolist()==[False,True,False]
    assert strata["nonself"].tolist()==[False,False,True]
    assert strata["phosphatase"].tolist()==[False,True,False]


def test_medium_clone_is_a_global_design_choice_only():
    pred=np.zeros((4,2,2))
    labels=["balance","alternate_medium","zero","feedback"]
    assert score.nominal("Gross",labels,pred)=={0,1}
    assert score.nominal("Feng",labels,pred)=={0}
    pred[1,1,1]=1.
    assert score.nominal("Gross",labels,pred)=={0}
    names,spec=score.build_field(labels)
    parts=score.groups(spec,{0,1})
    assert parts["single"]==[2,3] and len(parts["pair"])==3
    assert len(parts["own_pairs"])==15
    assert len(parts["field"])==5


def test_reselection_matches_literal_resampling_and_cluster_omissions():
    y=np.array([[1.,-1.],[2.,2.],[-1.,-2.]])
    genes=np.array(["B","B","A"])
    pred=np.stack([y*.8,np.zeros_like(y),np.ones_like(y),-np.ones_like(y)])
    labels=["balance","zero","positive","negative"]
    names,spec=score.build_field(labels)
    groups=score.groups(spec,{0})
    mixed=np.array([w*pred[i]+(1-w)*pred[j] for i,j,w in spec])
    sample=np.random.default_rng(660).integers(2,size=(251,2))
    for equal in (True,False):
        totals,sizes,points=score.metrics(y,pred,genes,spec,equal)
        def risk(draw):
            blocks=[abs(mixed[:,genes==g]-y[genes==g]).mean(2) for g in np.array(["A","B"])[draw]]
            return (np.stack([b.mean(1) for b in blocks]).mean(0) if equal
                    else np.hstack(blocks).mean(1))
        draw_losses=np.array([risk(d) for d in sample])
        np.testing.assert_allclose(points["mae"],risk([0,1]))
        assert points["direction"][1]==.5 and points["calls"][1]==0
        comparisons=score.infer(totals,sizes,names,groups,251,chunk=2)
        for label,idx in list(groups.items())+[("zero",[1]),(names[-1],[len(names)-1])]:
            losses=draw_losses[:,idx].min(1)
            diff=losses-draw_losses[:,0]
            row=comparisons[label]
            low,high=np.quantile(diff,[.0125,.9875])
            assert row["lower_97_5"]==pytest.approx(low)
            assert row["upper_97_5"]==pytest.approx(high)
            assert row["gain"]==pytest.approx(risk([0,1])[idx].min()-risk([0,1])[0])
            assert row["omissions"]==pytest.approx([risk([i])[idx].min()-risk([i])[0] for i in [1,0]])


def test_undefined_percent_and_tiny_strata_do_not_create_success():
    names,spec=score.build_field(["balance","perfect","other"])
    groups=score.groups(spec,{0})
    totals=np.ones((2,len(names)))
    totals[:,1]=0.
    records=score.infer(totals,np.ones(2),names,groups,10)
    assert records["field"]["gain"]==-1
    assert records["field"]["lower_pct_95"] is None
    small=score.infer(totals[:1],np.ones(1),names,groups,10)
    assert small["field"]["omissions"]==[] and small["field"]["draws"]==0
    assert small["field"]["lower_95"] is None


def test_repeated_roster_and_direct_profile_output(tmp_path):
    a=assay()
    a["gene"]=np.array(["B","C","A"])
    names=["balance","zero","control"]
    p=np.nan_to_num(np.stack([a["log2fc"]*.9,np.zeros((3,2)),a["log2fc"]]))
    field,spec=score.build_field(names)
    parts=score.groups(spec,{0})
    path=tmp_path/"evaluation.json.gz"
    y=a["log2fc"]
    mask=a["complete"]
    report=score.evaluate(path,a,y,p,mask,False,field,spec,parts,31)
    assert report["observations"]==4 and report["substrates"]==2
    body=score.read_output(path)
    assert body["channels"]==["a","c"] and body["genes"]==["A","B"]
    assert len(body["mae"])==len(field) and len(body["comparisons"])==len(field)+3
    assert "omissions" in body["comparisons"]["zero"]
    assert "omissions" not in body["comparisons"][field[-1]]
    assert body["comparisons"]["field"]["gain"]<0
    assert body["comparisons"][field[-1]]["max_drop"]>=body["comparisons"][field[-1]]["min_drop"]
    curves=score.profiles(a,p,mask,names)
    assert len(curves)==3*2*2
    assert curves[0]["minute"]==2 and curves[0]["channel"]=="a"
    assert curves[0]["error"]==pytest.approx(.3)
    assert curves[0]["direction"]==1


def test_reject_changed_lock_before_references(tmp_path):
    root=tmp_path/"2026-12-18-systems-site-kinetics"/"issued"
    root.mkdir(parents=True)
    (root/"issued.json").write_text("{}")
    with pytest.raises(ValueError,match="Changed source"):
        score.load(tmp_path,"0"*64,"a"*64)


def test_full_synthetic_packet_and_omissions(tmp_path,monkeypatch):
    labels=np.array(["balance","zero","mean","alternate_medium","scale200"])
    a=assay()
    a["gene"]=np.array(["B","C","A"])
    predictions=np.ones((5,3,3))
    predictions[4]*=2.
    predictions[1]=0
    predictions[2]*=.2
    predictions[:,0]=0
    p={"names":labels,"minutes":np.array([0,2,4]),"predictions":predictions}
    monkeypatch.setattr(score,"load",lambda *_:({"Feng":p},{"Feng60":(a,{})}))
    monkeypatch.setattr(score,"resources",lambda:None)
    dest=tmp_path/"synthetic"
    score.assess(tmp_path,dest,"lock","ref")
    index=score.json.loads((dest/"index.json").read_text())
    assert index["Feng60.main.corrected"]=={"empty":True}
    assert index["Feng60.time.direct"]==index["Feng60.all.direct"]
    assert (dest/"assessment.json").is_file()


def test_symbolic_clone_is_preserved_in_primary_and_excluded_only_from_distinct():
    labels=["balance","alternate_medium","scale200","scale10","scale25","scale50","zero","reverse","other"]
    unit=np.arange(4,dtype=float).reshape(2,2)
    p=np.stack([m*unit for m in (1,1,2,.1,.25,.5,0,-1,0)])
    names,spec=score.build_field(labels)
    parts=score.groups(spec,{0,1})
    score.secondary(parts,spec,labels,p)
    assert [names[i] for i in parts["field"] if i not in parts["distinct"]]==["50%:scale200+zero"]
    assert names.index("50%:scale200+other") in parts["distinct"]
    assert names.index("50%:balance+zero") in parts["own_pairs"]
    p[6,1,1]=1.
    with pytest.raises(ValueError):
        score.secondary(parts,spec,labels,p)
