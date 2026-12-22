"""Predict single metabolic gene deletion effects on a separate Human2 or MCF10A steady-state model."""

import argparse
from hashlib import sha256
import json
import logging
from pathlib import Path
import sys


def simulate_deletions(model):
    wild_type = model.optimize()
    if wild_type.status != "optimal" or wild_type.objective_value <= 0:
        raise ValueError("Original model must have positive, optimal biomass")
    maximum = float(wild_type.objective_value)
    flux = wild_type.fluxes.to_dict()
    genes, cache = {}, {}
    checks = 0
    for gene in sorted(model.genes, key=lambda g: g.id):
        # Evaluate Boolean gene rules, including alternative isoenzymes.
        blocked = tuple(
            sorted(r.id for r in gene.reactions if not r.gpr.eval({gene.id}))
        )
        nonzero = any(flux[r] != 0.0 for r in blocked)
        zero_witness = not nonzero
        check_witness = (
            zero_witness and blocked and checks < 16 and blocked not in cache
        )
        if blocked in cache:
            growth, status = cache[blocked]
        elif zero_witness and not check_witness:
            # The unmodified optimum is a feasible witness for this deletion.
            growth, status = maximum, "optimal"
        else:
            with model:
                for r in blocked:
                    model.reactions.get_by_id(r).bounds = (0.0, 0.0)
                value = model.slim_optimize()
                status = model.solver.status
                growth = (
                    float(value)
                    if status == "optimal"
                    else 0.0 if status == "infeasible" else None
                )
            if check_witness:
                checks += 1
                if growth is None or abs(growth / maximum - 1) > 1e-6:
                    raise RuntimeError("WT optimum witness failed numerical replay")
        cache[blocked] = growth, status
        loss = (
            None
            if growth is None
            else round(max(0.0, min(1.0, 1 - growth / maximum)), 6)
        )
        genes[gene.id] = dict(
            name=gene.name,
            blocked_reactions=len(blocked),
            growth=growth,
            loss=loss,
            status=status,
            wt_zero_witness=zero_witness,
        )
    return dict(wild_type_growth=maximum, witness_checks=checks, genes=genes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--model", choices=["human2", "context"], required=True)
    args = p.parse_args()
    sys.path[:0] = [str(args.root / "scripts"), str(args.root / "src")]
    from reproduce_metabolism import apply_hams_regression_medium, configure_solver
    import cobra

    logging.getLogger("cobra").setLevel(logging.ERROR)
    base = args.root / "artifacts/metabolism"
    if args.model == "human2":
        source = base / "human2.xml"
        model = cobra.io.read_sbml_model(str(source))
        configure_solver(model)
        if apply_hams_regression_medium(model, base / "human2_tasks.txt")["unresolved"]:
            raise ValueError("Unresolved Ham medium")
    else:
        source = base / "mcf10a_regp20.mat"
        model = cobra.io.load_matlab_model(
            str(source), variable_name="GP_model_20perc_bounds"
        )
        configure_solver(model)
    model.solver.configuration.timeout = 20
    scores = simulate_deletions(model)
    scores["input_sha256"] = sha256(source.read_bytes()).hexdigest()
    scores["model"] = args.model
    print(json.dumps(scores, sort_keys=True, allow_nan=False))
