"""Synthetic six-owner accounting/certificate controls, no source model solve."""
import copy
import io
import os
import tempfile
import weakref
import importlib.util
from pathlib import Path
import unittest
import numpy as np
from scipy.sparse import csr_matrix

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('six_resources',ROOT/'scripts/run_three_gene_resources.py')
stage=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(stage)


def references():
    return [{'event':name,'kind':'RNA' if name.endswith('_RNA') else 'protein',
             'length':2,'counts':{'A':2,'C':0,'G':0,'U':0} if name.endswith('_RNA') else {'A':2},
             'reference':name,'sequence_sha256':'a'*64} for name in stage.NAMES[:4]]


def spry():
    return {'passed':True,'source_cell_isoform_resolved':False,'facts':{
        'RNA':{'accession':'NM_005842.4','length':2286,'base_counts':dict(A=2286,C=0,G=0,U=0),'RNA_U_sha256':'b'*64},
        'protein':{'accession':'NP_005833.1','length':315,'AA_counts':{'A':315},'sha256':'c'*64},
        'encoding':{'table1_CDS_equals_annotation_and_separate_protein':True,'RNA_and_protein_equal_MANE':True}}}


class ResourceTests(unittest.TestCase):
    def test_block_allocation_can_reject_a_logically_small_enough_journal(self):
        with self.assertRaises(ValueError):stage.journal_budget([10000,11000])
        actual=stage.journal_budget([12760,6674])
        self.assertEqual(actual['allocated_upper'],2047985)
        self.assertLessEqual(actual['total'],2097152)

    @unittest.skipUnless(os.getuid()==1000,'Registered Ubuntu owner UID required')
    def test_actual_journal_guard_counts_allocated_blocks_and_directory(self):
        with tempfile.TemporaryDirectory(prefix='vhcell-resource-test-') as directory:
            p=Path(directory);os.chmod(p,0o700)
            with os.fdopen(os.open(p/'two_bytes.json',os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600),'wb') as stream:stream.write(b'{}')
            with self.assertRaises(ValueError):stage.journal_usage(p,2)
            self.assertGreater(stage.journal_usage(p,2097152),2)

    def test_source_and_actual_execution_envelope_are_both_authenticated(self):
        source={'schema':'three_gene_expression_v5','status':'FROZEN','limits':{
            'RSS_bytes':2684354560,'MemAvailable_min_bytes':6442450944,
            **{k:v for k,v in stage.ENVELOPE_LIMITS.items() if k in ['CPU_seconds','child_wall_seconds','whole_wall_seconds','rolling_reserve_bytes']}},
            'input_sha256':{stage.SOURCE_CONTROLLER:'d'*64,'scripts/supervise_lm_payloads.py':'e'*64}}
        envelope={'schema':'three_gene_execution_envelope_v1','status':'FROZEN','source_protocol':stage.SOURCE_PLAN,
            'source_sha256':stage.SOURCE_SHA,'limits':dict(stage.ENVELOPE_LIMITS),
            'source_approvals':dict.fromkeys(stage.SOURCE_APPROVALS,'a'*64),
            'input_sha256':{stage.ACTUAL_CONTROLLER:'f'*64}}
        seals={'source':stage.SOURCE_SHA,'envelope':stage.ENVELOPE_SHA,'launch':'1'*64,'summary':'2'*64,'raw':'3'*64}
        launch={'protocol_sha256':seals['source'],'source_protocol_sha256':seals['source'],
            'envelope_sha256':seals['envelope'],'launcher_sha256':'f'*64,'source_launcher_sha256':'d'*64,
            'watchdog_sha256':'e'*64,'source_approval_sha256':envelope['source_approvals'],
            'approval_sha256':dict.fromkeys(stage.ENVELOPE_APPROVALS,'b'*64),'limits':dict(stage.ENVELOPE_LIMITS),
            'core_limits':[0,0],'resources_before':{'MemAvailable_bytes':8589934592,'owned_RSS_bytes':100},
            'command':[str(stage.ROOT/'.venv/bin/python'),'-B',str(stage.ROOT/'scripts/run_python.py'),'-B',
                str(stage.ROOT/stage.SOURCE_WORKER),'--run',str(stage.ROOT/stage.SOURCE_PLAN),'--sha256',seals['source']]}
        ended={**{k:launch[k] for k in ['protocol_sha256','source_protocol_sha256','envelope_sha256','launcher_sha256',
            'source_approval_sha256','approval_sha256','limits','core_limits']},'passed':True,'all_pins_unchanged_after':True,
            'controller_returncode':0,'stop_reason':None,'owned_descendants_remaining_at_exit':[],
            'launch_sha256':seals['launch'],'summary_sha256':seals['summary'],'raw_sha256':seals['raw'],
            'resources_after':{'MemAvailable_bytes':6442450944,'owned_RSS_bytes':100},'aggregate_RSS_peak_bytes':2147483648}
        stage.validate_execution(source,envelope,launch,ended,seals)
        for change in ['source','envelope','controller','approval','limits','preflight','cleanup']:
            bad_launch=copy.deepcopy(launch);bad_exit=copy.deepcopy(ended)
            if change=='source':bad_launch['source_protocol_sha256']='0'*64
            elif change=='envelope':bad_exit['envelope_sha256']='0'*64
            elif change=='controller':bad_launch['launcher_sha256']=bad_launch['source_launcher_sha256']
            elif change=='approval':bad_exit['approval_sha256']={}
            elif change=='limits':bad_launch['limits']['RSS_bytes']=2684354560
            elif change=='preflight':bad_launch['resources_before']['MemAvailable_bytes']=8589934591
            else:bad_exit['owned_descendants_remaining_at_exit']=[{'pid':123}]
            with self.subTest(change=change),self.assertRaises(ValueError):stage.validate_execution(source,envelope,bad_launch,bad_exit,seals)

    def test_prospective_resource_memory_envelope_is_two_gib_with_eight_before_start(self):
        self.assertEqual(stage.LIMITS['RSS_bytes'],2147483648)
        self.assertEqual(stage.LIMITS['prelaunch_MemAvailable_bytes'],8589934592)
        stage.check_memory(8589934592,2147483648,prelaunch=True)
        stage.check_memory(6442450944,2147483648)
        with self.assertRaises(RuntimeError):stage.check_memory(8589934591,0,prelaunch=True)
        with self.assertRaises(RuntimeError):stage.check_memory(6442450943,0)
        with self.assertRaises(RuntimeError):stage.check_memory(8589934592,2147483649)

    def test_future_file_bytes_are_not_double_credited_against_remaining_caps(self):
        before=stage.reserved_bounds(1000000,2000000000,20000,10000,0,5000,1310720)
        pending=stage.reserved_bounds(1000000,2000000000,20000,10000,0,5000,1310720,extra=1000)
        after=stage.reserved_bounds(1001000,1999999000,21000,10000,0,5000,1310720)
        self.assertEqual(before,pending);self.assertEqual(before,after)

    def test_union_construction_consumes_originals_and_drops_intermediate_models(self):
        class Model:
            def __init__(self,steps=0):self.steps=steps;self.cycle=self
        models={n:Model() for n in stage.CONTEXTS};originals=[weakref.ref(m) for m in models.values()];copies=[]
        def builder(model,counts,**kwargs):
            clone=Model(model.steps+1);copies.append(weakref.ref(clone))
            return clone,{'polymerization_reaction':'RNA'+str(clone.steps),'translation_reaction':'P'+str(clone.steps)}
        refs=stage.append_references(references(),spry())
        unions,audits=stage.build_unions(models,refs,builder,builder)
        self.assertFalse(models);self.assertTrue(all(r() is None for r in originals))
        self.assertEqual(sum(r() is not None for r in copies),2)
        self.assertEqual([u.steps for u in unions.values()],[6,6])
        self.assertEqual([len(a) for a in audits.values()],[6,6])

    def test_completed_source_and_envelope_are_not_reserved_again(self):
        policy={'open_phases':{'six_owner_resources':{},'six_owner_independent_review':{'remaining_bytes':16384}}}
        self.assertEqual(stage.other_reservation(policy),16384)
        policy['open_phases']['closed_source']={}
        with self.assertRaises(ValueError):stage.other_reservation(policy)

    def test_draft_cannot_reach_source_intake_or_model_loader(self):
        with self.assertRaises(ValueError):stage.require_plan({'status':'DRAFT'})

    def test_dense_returned_journal_is_bounded_before_any_solver_call(self):
        sizes=[]
        for count in [5,10]:
            buffer=io.BytesIO();np.save(buffer,np.zeros(count,dtype='<f8'),allow_pickle=False)
            sizes.append(len(buffer.getvalue()))
        budget=stage.journal_budget([5,10])
        self.assertEqual(budget['vectors'],12*sum(sizes))
        self.assertLessEqual(budget['total'],2097152)
        with self.assertRaises(ValueError):stage.journal_budget([65535,65535])

    def test_expression_intake_requires_complete_nested_proofs_and_literal_owners(self):
        labels=lambda x:np.asarray(x,dtype='S32')
        from vhcell.three_gene_expression import RETAINED_STATES,SPRY2_FORMS
        states=list(RETAINED_STATES);plan={'schema':'three_gene_expression_v5','status':'FROZEN',
            'times':list(stage.TIMES),'events':stage.EVENTS,'conditions':[{'name':n} for n in stage.CONDITIONS],
            'input_sha256':{},'control':{},'retained_states':states,'birth_rate_ceiling_mol_s':dict.fromkeys(stage.NAMES,1e-23),
            'criteria':{'strict_source_inputs':['m_PTEN','m_DUSP6','m_SPRY2','ag_PTEN','ag_DUSP6','ag_SPRY2','ig_SPRY2','EIF4E','ppERKnuc','pRSKnuc'],
                'native_state_floor_nM':-1e-9,'SPRY2_aggregate_minimum_nM':0.}}
        rates=np.full((6,10,6),1e-25);rates[4:,:,4]=0;births=rates*np.asarray(stage.TIMES)[None,:,None]
        saved=dict(states=np.zeros((6,10,43)),rates=rates,births=births,times=np.asarray(stage.TIMES),
            condition_ids=np.arange(6),state_ids=np.arange(43),event_ids=np.arange(6),state_labels=labels(states),
            event_labels=labels(stage.NAMES),condition_labels=labels(stage.CONDITIONS),
            reaction_labels=labels([e['reaction'] for e in stage.EVENTS]),product_labels=labels([e['product'] for e in stage.EVENTS]))
        saved['states'][:,:,states.index('Sp')]=1
        summary={'schema':'three_gene_expression_result_v3','passed':True,'failure':None,'all_pins_unchanged_after':True,
            'protocol_sha256':'x','completed_conditions':list(stage.CONDITIONS),'conditions':{},
            'in_memory_full_state_convergence':{n:dict(all_state_maximum_normalized_error=0,cumulative_maximum_normalized_error=0,
                per_event_cumulative_maximum_normalized_error=dict.fromkeys(stage.NAMES,0)) for n in stage.CONDITIONS[::2]},
            'legacy_in_memory_comparisons':{n:dict(all1196_states=0,old_four_counters=0) for n in ['no_EGF','EGF_1nM','EGF_1nM_tight']},
            'experimental_validation':False,'metabolic_allocation_solved':False,'source_cell_isoform_inferred':False}
        for i,n in enumerate(stage.CONDITIONS):
            keys=['counter_map','six_rate_replay','rate_ceiling','integral_ceiling','SPRY2_RHS_balance','PTEN_RNA_state','PTEN_RNA_counter']
            if 'TCoff' in n:keys+=['SPRY2_RNA_decay','SPRY2_protein_initial_RNA_bound']
            summary['conditions'][n]=dict(passed=True,SPRY2_pool={'passed':True},maximum_normalized_errors=dict.fromkeys(keys,0),final_birth_mol=births[i,-1].tolist(),
                domain=dict(minimum_native_nM=0,minimum_actual_input_nM=0,SPRY2_component_minimum_nM=0,
                    SPRY2_negative_component_cells=0,SPRY2_aggregate_minimum_nM=1,individual_SPRY2_forms_exactly_nonnegative=True))
        manifest=dict(protocol_sha256='x',input_sha256={},event_records=stage.EVENTS,control={})
        stage.validate_expression(plan,summary,manifest,saved,'x')
        old_plan={**plan,'schema':'three_gene_expression_v3'}
        with self.assertRaises(ValueError):stage.validate_expression(old_plan,summary,manifest,saved,'x')
        with self.assertRaises(ValueError):stage.validate_expression(plan,summary,manifest,saved,'different_execution_hash')
        signed=copy.deepcopy(saved);signed['states'][0,2,states.index('Sp_E1HE4')]=-1e-28
        signed_summary=copy.deepcopy(summary);signed_summary['conditions']['no_EGF']['domain'].update(
            minimum_native_nM=-1e-28,SPRY2_component_minimum_nM=-1e-28,
            SPRY2_negative_component_cells=1,individual_SPRY2_forms_exactly_nonnegative=False)
        stage.validate_expression(plan,signed_summary,manifest,signed,'x')
        for mutation in ['strict_input','aggregate','native_floor']:
            bad=copy.deepcopy(saved)
            if mutation=='strict_input':bad['states'][0,2,states.index('m_SPRY2')]=-1e-28
            elif mutation=='native_floor':bad['states'][0,2,states.index('PTEN')]=-1e-8
            else:
                bad['states'][:,:, [states.index(n) for n in SPRY2_FORMS]]=0
                bad['states'][0,2,states.index('Sp_E1HE4')]=-1e-28
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):stage.validate_expression(plan,summary,manifest,bad,'x')
        for mutation in ['failed','nested','missing_proof','wrong_convergence_owner']:
            bad=copy.deepcopy(summary)
            if mutation=='failed':bad['passed']=False
            elif mutation=='nested':bad['conditions']['no_EGF']['SPRY2_pool']['passed']=False
            elif mutation=='missing_proof':bad['conditions']['no_EGF']['maximum_normalized_errors']={}
            else:bad['in_memory_full_state_convergence']['other']=bad['in_memory_full_state_convergence'].pop('no_EGF')
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):stage.validate_expression(plan,bad,manifest,saved,'x')

    def test_exact_reference_owner_order_and_fail_closed_encoding(self):
        prior=references();refs=stage.append_references(prior,spry())
        self.assertEqual([x['event'] for x in refs],list(stage.NAMES));self.assertEqual(prior,references())
        self.assertEqual([stage.objective_scale(x) for x in refs],[2,1,2,1,2286,1])
        for change in ['failed','assigned','wrong_version','composition','encoding']:
            source=copy.deepcopy(spry())
            if change=='failed':source['passed']=False
            elif change=='assigned':source['source_cell_isoform_resolved']=True
            elif change=='wrong_version':source['facts']['RNA']['accession']='NM_005842.5'
            elif change=='composition':source['facts']['protein']['AA_counts']['A']+=1
            else:source['facts']['encoding']['RNA_and_protein_equal_MANE']=False
            with self.subTest(change=change),self.assertRaises(ValueError):stage.append_references(prior,source)
        with self.assertRaises(ValueError):stage.append_references(prior[::-1],spry())

    def test_six_own_rates_and_factorized_costs(self):
        refs=stage.append_references(references(),spry());rates=np.array([0.,1e-25,0.,2e-25,0.,3e-25])
        request=stage.requests(rates);np.testing.assert_allclose(request,rates*3.6e16,rtol=1e-15,atol=0)
        ledger=stage.ledger(refs,rates)
        self.assertEqual(ledger['birth_mol'],rates.tolist())
        self.assertEqual(ledger['per_event'][4]['NTP'],spry()['facts']['RNA']['base_counts'])
        self.assertEqual(ledger['per_event'][5]['charging_ATP_to_AMP'],315)
        self.assertEqual(ledger['per_event'][5]['elongation_GTP_to_GDP'],628)
        self.assertEqual(ledger['per_event'][4]['PPi'],2285)
        for bad in [rates[:-1],np.full(6,np.nan),-np.ones(6)]:
            with self.assertRaises(ValueError):stage.requests(bad)

    def test_sparse_basis_is_exact_including_tiny_negative_and_literal_zero(self):
        a=np.zeros((7,20));a[:,0]=1.;a[1,2]=1e-26;a[2,4]=-2.3;a[3,5]=-0.
        payload=stage.pack_basis({'toy':a});restored=stage.unpack_basis(payload)['toy']
        self.assertTrue(np.array_equal(a.view('u8'),restored.view('u8')));self.assertEqual(restored[1,2],1e-26)
        with self.assertRaises(ValueError):stage.pack_basis({'toy':np.full((7,20),np.nan)})

    def test_common_background_six_axes_admit_jointly_not_independently(self):
        from vhcell.joint_resources import prepare_joint_certificate,joint_flux_witness
        ids=['feed','maintenance']+[x for i in range(6) for x in ['T'+str(i),'P'+str(i)]]
        matrix=np.zeros((7,14));matrix[0,:2]=[1,-1]
        for i in range(6):matrix[0,2+2*i]=-1;matrix[1+i,2+2*i:4+2*i]=[1,-1]
        matrix=csr_matrix(matrix);bounds=np.array([[1,2],[1,1]]+[[0,1]]*12)
        base=np.zeros(14);base[:2]=1;endpoints=[]
        for i in range(6):
            peak=base.copy();peak[0]=2;peak[2+2*i:4+2*i]=1
            endpoints.append({'capacity':1.,'certificate_status':'numerical_endpoint_certificate',
                'translation_reaction':'T'+str(i),'delivery_reaction':'P'+str(i),'_reaction_ids':ids,
                '_zero_fluxes':base.copy(),'_capacity_fluxes':peak,'_stoichiometry':matrix})
        cert=prepare_joint_certificate(endpoints,matrix,bounds)
        self.assertFalse(joint_flux_witness(cert,np.full(6,.2))['admitted'])
        accepted=joint_flux_witness(cert,np.full(6,.125));self.assertTrue(accepted['admitted'])
        self.assertEqual(accepted['fluxes'][1],1.)
        request=np.zeros(6);request[5]=.5;single=joint_flux_witness(cert,request)
        self.assertTrue(single['admitted']);self.assertTrue(np.array_equal(single['task_fluxes'],request))
        # Source sample requests and a continuous ceiling share the same
        # background and all six axes; none is an independent admission.
        accepted=stage.admissions(cert,np.full((6,10,6),.125),np.full(6,.125))
        self.assertTrue(accepted['passed']);self.assertEqual(accepted['witnesses'],68)
        self.assertFalse(stage.admissions(cert,np.full((6,10,6),.2),np.full(6,.2))['passed'])


if __name__=='__main__':unittest.main()
