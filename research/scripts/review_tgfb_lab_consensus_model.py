"""Verify exactly which physical reactions differ between the exported consensus and parent cells."""
import gzip
from hashlib import sha256

import libsbml

from score_flat90_transfer import RESULTS, ROOT, read_json, require, save, sha
from simulate_ieg_translation_metabolism import audit_laws, EXTRA_REACTIONS
from simulate_tgfb_six_day_native import native_model


def changed_births(parent, candidate, old_births, new_births):
    before, after = (libsbml.readSBMLFromString(s) for s in (parent,candidate))
    a,b = before.getModel(),after.getModel()
    require(a.getNumReactions()==b.getNumReactions(),"Unexpected reaction count")
    editable={reaction:gene for gene,reaction in {**old_births,**new_births}.items() if gene!="MYC"}
    changed={}
    for reaction in a.getListOfReactions():
        rid = reaction.getId()
        revised=b.getReaction(rid)
        require(revised is not None, "Missing reaction")
        if reaction.toSBML()!=revised.toSBML():
            require(rid in editable and revised.getNumProducts()==1 and
                    revised.getProduct(0).getSpecies()=="m_"+editable[rid],"Changed non-target reaction")
            changed[editable[rid]]=rid
            # Restore only kinetic law maths before demanding whole-document equality.
            restored = revised.getKineticLaw().setMath(reaction.getKineticLaw().getMath())
            require(restored==libsbml.LIBSBML_OPERATION_SUCCESS,"Cannot replay original kinetic law")
    require(libsbml.writeSBMLToString(after)==libsbml.writeSBMLToString(before),"Changes outside RNA kinetic maths")
    return changed


def review():
    exported = ROOT/"models/MCF10A-TGF-lab-consensus.xml.gz"
    original,parent,old_births,_ = native_model("weighted",myc_emt=True)
    _,candidate,new_births,roster = native_model("consensus",myc_emt=True)
    require(gzip.decompress(exported.read_bytes())==candidate.encode(),"Export differs from executable model")
    changed = changed_births(parent,candidate,old_births,new_births)
    require(audit_laws(candidate)==audit_laws(original) and audit_laws(candidate,EXTRA_REACTIONS)==audit_laws(original,EXTRA_REACTIONS),
            "Changed one or more funded translation laws")
    forecasts=read_json(RESULTS/"tgfb_lab_consensus_native_forecast.json.gz")
    return dict(parent_xml_sha256=sha256(parent.encode()).hexdigest(),candidate_xml_sha256=sha256(candidate.encode()).hexdigest(),
                export_gz_sha256=sha(exported),changed_RNA_birth_reactions=changed,all_other_SBML_identical=True,
                unchanged_funded_translation_laws=9,positive_or_negative_exposure_gains=sum(row["gain"]!=0 for row in roster.values()),
                numeric_checks=forecasts["full_cell_checks"],inactive_control_relative_error=forecasts["inactive_control_relative_error"])


if __name__=="__main__":
    save(RESULTS/"tgfb_lab_consensus_model_audit.json",review())
