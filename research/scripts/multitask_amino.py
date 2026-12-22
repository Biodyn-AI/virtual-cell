"""Test early-to-late amino-acid labeling and a serine-to-glycine coupling ablation."""
import argparse
import json
from pathlib import Path

import numpy as np

from metabolic_lactate_isotope import simplex
from multitask_carbon import (CANDIDATES, carbon_transitions, freeze, grouped_losses, prepare,
                              profile_distance, project_profiles, score)
from vhcell.landmark_transfer import fit_landmark_transfer, group_folds


AMINO = {"Ser": slice(0, 4), "Gly": slice(4, 7)}
EXTENDED = CANDIDATES + ("transition_plus_shared", "serine_glycine_coupled")


def two_carbon(serine):
    labels = np.arange(3)
    return serine[:, :3] * (1 - labels / 3) + serine[:, 1:] * ((labels + 1) / 3)


def coupling_gain(change, error):
    denominator = np.square(change).sum()
    return float(np.clip((change * error).sum() / denominator, 0, 1)) if denominator else 0.0


def choose_transition(x, y, groups):
    folds = group_folds(groups)
    penalties = (0.0, 0.001, 0.01, 0.1, 1.0)
    scores = []
    for penalty in penalties:
        loss = np.empty(len(y))
        for fold in np.unique(folds):
            test = folds == fold
            estimate = carbon_transitions(x[~test], y[~test], x[test], penalty, AMINO)
            loss[test] = profile_distance(estimate, y[test], AMINO).mean(axis=1)
        scores.append(grouped_losses(groups, loss)[1].mean())
    return penalties[np.argmin(scores)]


def extend(x, y, groups, q, folder):
    anchors = np.empty_like(y)
    folds = group_folds(groups)
    for fold in np.unique(folds):
        held = folds == fold
        penalty = choose_transition(x[~held], y[~held], groups[~held])
        anchors[held] = carbon_transitions(x[~held], y[~held], x[held], penalty, AMINO)
    strength = choose_transition(x, y, groups)
    query_anchor = carbon_transitions(x, y, q, strength, AMINO)
    residual = fit_landmark_transfer(x, y - anchors, groups)
    corrected = project_profiles(query_anchor + residual.predict(q), AMINO)
    # Subtract historical changes so a constant offset cannot masquerade as coupling.
    change = two_carbon(anchors[:, :4] - x[:, :4])
    mean_change = change.mean(axis=0)
    gain = coupling_gain(change - mean_change, y[:, 4:] - anchors[:, 4:])
    coupled = query_anchor.copy()
    coupled[:, 4:] = simplex(query_anchor[:, 4:] + gain * (two_carbon(query_anchor[:, :4] - q[:, :4]) - mean_change))
    residual.save(folder / "amino_residual_fit.npz")
    np.savez_compressed(folder / "amino_transition_fit.npz", x=x, y=y, penalty=strength,
                        coupling=gain, mean_serine_change=mean_change)
    return {"transition_plus_shared": corrected, "serine_glycine_coupled": coupled,
            "coupling_disabled": query_anchor}, {"transition_penalty": strength, "coupling_gain": gain}


def evaluate(source, folder):
    score(source, folder, AMINO, EXTENDED)
    with np.load(folder / "G_evaluation.npz") as bank:
        losses = {}
        for method in ("serine_glycine_coupled", "coupling_disabled", "transition_plus_shared"):
            values = profile_distance(bank[method], bank["truth"], AMINO)[:, 1]
            losses[method] = grouped_losses(bank["groups"], values)[1]
        effect = losses["coupling_disabled"] - losses["serine_glycine_coupled"]
        rng = np.random.default_rng(20261206)
        draws = rng.choice(effect, size=(5000, len(effect)), replace=True).mean(axis=1)
        ablation = dict(glycine_total_variation={k: float(v.mean()) for k, v in losses.items()},
                        advantage=float(effect.mean()), interval95=np.quantile(draws, [.025, .975]).tolist())
    path = folder / "scores.json"
    stats = json.loads(path.read_text())
    stats["G"]["glycine_ablation"] = ablation
    path.write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "freeze", "score"))
    p.add_argument("folder", type=Path)
    p.add_argument("--source", type=Path)
    args = p.parse_args()
    if args.stage == "prepare":
        prepare(args.source, args.folder, AMINO, ("G",))
    elif args.stage == "freeze":
        freeze(args.folder, AMINO, ("G",), extend)
    else:
        evaluate(args.source, args.folder)
