"""Calculate the branch probability for each native captured RasGDP molecule and audit Gross rescue."""
import argparse
from pathlib import Path
import re
from statistics import mean

from score_flat90_transfer import RESULTS, read_json, require, save, sha


def capture_probabilities(product, release, decay, factor):
    require(product > 0 and factor > 0 and min(release, decay) >= 0, 'Invalid competing reaction exits')
    native = product / (product + release + decay)
    increased = factor*product / (factor*product + release + decay)
    return dict(native_product_probability=native, scaled_product_probability=increased,
                upper_conversion_gain_per_capture=1/native)


def review(xml):
    import libsbml
    from forecast_egf_sos_transfer import OUTPUT

    forecast = read_json(OUTPUT)
    require(sha(xml) == forecast['parent_sha256'], 'Different intact biological model')
    doc = libsbml.readSBMLFromFile(str(xml))
    model = doc.getModel()
    by_carrier = {k['substrate']: {} for k in forecast['experimental_rate_constants'].values()}
    for rx in model.getListOfReactions():
        reactants = [r.getSpecies() for r in rx.getListOfReactants()]
        products = [r.getSpecies() for r in rx.getListOfProducts()]
        for carrier in set(reactants+products).intersection(by_carrier):
            apo = carrier.removesuffix('_RasD')
            if carrier in products and set(reactants) == {apo, 'RasD'}:
                kind = 'capture'
            elif reactants == [carrier] and set(products) == {apo, 'RasD'}:
                kind = 'GDP_release'
            elif reactants == [carrier] and set(products) == {apo, 'RasT'}:
                kind = 'GTP_production'
            elif reactants == [carrier] and not products:
                kind = 'complex_decay'
            else:
                raise ValueError('Unregistered additional exit or entry for ' + carrier)
            formula = libsbml.formulaToL3String(rx.getKineticLaw().getMath())
            key, = re.findall(r'\bk\d+\b', formula)
            terms = formula.split(' * ')
            require(sorted(terms)==sorted([key,*reactants,'Cytoplasm']), 'Nonlinear or non-cytosolic branch')
            require(kind not in by_carrier[carrier], 'Repeated competing exit')
            by_carrier[carrier][kind] = dict(reaction=rx.getId(), parameter=key, rate=model.getParameter(key).getValue())
    for ledger in by_carrier.values():
        require(len(ledger) == 4, 'RasGDP encounter is missing an entry or exit')
        ledger['conditional'] = capture_probabilities(ledger['GTP_production']['rate'], ledger['GDP_release']['rate'],
                                                       ledger['complex_decay']['rate'], forecast['fitted_factor'])
    historical = RESULTS/'egf_plc_rna_gene_dependence.json.gz'
    actual = read_json(historical)['genes']
    roster = read_json(RESULTS/'flat90_gupta_stock_freeze.json')
    genes = {}
    for gene in roster['target_ids']:
        observed = actual[gene]['observed_log2']
        errors = {}
        for arm, curves in forecast['arms'].items():
            c = curves['Gross']
            errors[arm] = mean(abs(o - c['rna_log2_vs_vehicle'][gene][c['minutes'].index(t)])
                               for o,t in zip(observed, (1440,2880), strict=True))
        genes[gene] = errors
    panels = {}
    for name, ids in [('all', roster['target_ids']), ('persistent', roster['repeat_misses'])]:
        panels[name] = {key: [g for g in ids if genes[g][first] - genes[g][second] > .05]
                        for key,first,second in [('regained_vs_off','plc_off','sos'),('worse_than_native','sos','native'),
                                                 ('better_than_native','native','sos')]}
    return dict(encounters=by_carrier, mean_absolute_RNA_error=genes, restored_RNA=panels,
                source_sha256={p.name:sha(p) for p in [xml, OUTPUT, historical, Path(__file__)]})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('xml', type=Path)
    path = RESULTS/'egf_sos_ras_capture_limits.json.gz'
    save(path, review(parser.parse_args().xml))
    print(sha(path))
