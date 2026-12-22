"""Seal full-cell Ser473 and total-AKT forecasts before inspecting Hillis S2B/S3B heights."""
from pathlib import Path
from forecast_hillis_alpelisib_akt import CLOCKS, FIT, OUT, PDF_SHA, PLAN, STARVATION, TWO_SOURCE
from score_flat90_transfer import RESULTS, read_json, require, save, sha

SEAL=RESULTS/'hillis_alpelisib_s473_registration.json.gz'
CHART_FILES={'quantification-000.png':'07f6dbd46df3b969add4b5c5e0a55a79bbcf5f2e680dc891d32e49e8df2150d8',
             'quantification-001.png':'55c7c5731570941ec44cf16821a791f3c1d2be5e55fa45df34fe9dfaf7d9cb3f'}


def register():
    report=read_json(OUT)
    require(report['minutes']==CLOCKS and report['source_pdf_sha256']==PDF_SHA and report['maximum_solver_difference']<1e-5,
            'Unresolved recipient clock or simulation')
    require(all(report['source_sha256'][p.name]==sha(p) for p in (FIT,TWO_SOURCE,STARVATION,PLAN)),
            'Changed pharmacodynamic source')
    return dict(registrar_sha256=sha(Path(__file__)),plan_sha256=sha(PLAN),forecast_sha256=sha(OUT),
                primary_pdf_sha256=PDF_SHA,chart_images_sha256=CHART_FILES,
                target='pAKT S473 divided by total AKT, BYL719+EGF vs EGF by matched clock',
                primary_model='tight',two_collections={'S2B':[5,1440,2880],'S3B':[1440,2880]})


if __name__=='__main__': save(SEAL,register())
