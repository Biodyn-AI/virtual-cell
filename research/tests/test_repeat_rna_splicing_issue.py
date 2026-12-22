import numpy as np
import pandas as pd
import pytest

from repeat_rna_splicing_issue import assemble, train_conventional, published
from repeat_rna_splicing_model import chase


def source_table():
    names = [f"ENSG{n:011d}" for n in range(120)]
    from repeat_rna_splicing_source import calibration_gene

    train = np.array([calibration_gene(g) for g in names])
    frame = pd.DataFrame(dict(gene=names, calibration=train))
    for h in (0, 2):
        for k, v in zip(("sl", "su", "ul", "uu"), (47, 73, 3, 7)):
            frame[k + str(h)] = v + np.arange(len(names)) % 7
    frame["sl4"] = np.where(train, 19, np.nan)
    frame["su4"] = np.where(train, 81, np.nan)
    return frame


def test_packet_prohibits_test_gene_labels_even_if_only_one_site_exposes_one():
    tables = {site: source_table() for site in ("Utrecht", "Boston")}
    packet = assemble(tables)
    assert not set(packet["train_genes"]) & set(packet["query_genes"])
    assert np.all(packet["train_y"] == 0.19)
    bank = train_conventional(packet)
    assert len(bank) >= 20
    assert all(v.shape == (len(packet["query_ids"]),) for v in bank.values())
    tables["Boston"].loc[~tables["Boston"].calibration, "su4"] = 0
    with pytest.raises(ValueError, match="four-hour"):
        assemble(tables)


def test_published_comparison_calls_original_solution_on_fraction_and_molecule_scales():
    def u(t, u0, alpha, beta):
        return u0 * np.exp(-beta * t)

    def s(t, s0, u0, alpha, beta, gamma):
        return chase(u0 * beta / gamma, s0, beta, gamma, t)[1]

    packet = assemble({site: source_table() for site in ("Utrecht", "Boston")})
    methods, receipt = published(packet, u, s)
    assert receipt["maximum_fraction_solution_difference"] < 1e-12
    assert len(methods) >= 3
    assert all(np.isfinite(v).all() for v in methods.values())
