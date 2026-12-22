"""Issue within-unit 2,3-DPG retention forecasts from the original cold-storage RBC model."""

import argparse
import copy
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.special import softmax

TURNOVER = (0.25, 0.5, 1, 2, 4, 8, 16)
CLOCK = (0.25, 0.5, 1, 2, 4)
TIMES = sorted({t * s for t in (0, 1, 3, 7, 14, 28) for s in CLOCK})
COFACTORS = {
    "f23DPG",
    "Mg23DPG",
    "oxyHb23DPG",
    "deoxyHb23DPG",
    "band3oxyHb23DPG",
    "band3deoxyHb23DPG",
    "BPGSP_B23PG",
}


def bounded_discriminant(kinetic_law):
    """Continue the nonincreasing source pH equation at its quadratic minimum."""
    namespace = "{http://www.w3.org/1998/Math/MathML}"
    roots = [
        node
        for node in kinetic_law.iter(namespace + "apply")
        if len(node) == 3
        and node[0].tag == namespace + "power"
        and node[2].tag == namespace + "cn"
        and float(node[2].text) == 0.5
    ]
    if len(roots) != 1:
        raise ValueError(
            "Expected the unique square root in the registered pH equation"
        )
    power = roots[0]
    discriminant = power[1]
    power.remove(discriminant)
    # (x + |x|) / 2 is max(x, 0). Avoid an SBML event, which would take
    # the source reaction's local kinetic parameters outside their scope.
    bounded = ET.Element(namespace + "apply")
    ET.SubElement(bounded, namespace + "divide")
    add = ET.SubElement(bounded, namespace + "apply")
    ET.SubElement(add, namespace + "plus")
    add.append(discriminant)
    absolute = ET.SubElement(add, namespace + "apply")
    ET.SubElement(absolute, namespace + "abs")
    absolute.append(copy.deepcopy(discriminant))
    ET.SubElement(bounded, namespace + "cn").text = "2"
    power.insert(1, bounded)


def modify_model(xml, multiplier, ph_multiplier, guanosine, bounded_ph=False):
    root = ET.fromstring(xml)
    ns = root.tag.partition("}")[0][1:]
    ET.register_namespace("", ns)
    ET.register_namespace("math", "http://www.w3.org/1998/Math/MathML")
    for reaction, parameter, scale in (
        ("BPGSP9", "k16", multiplier),
        ("pH_modified", "k", ph_multiplier),
    ):
        vs = root.findall(
            f".//{{*}}reaction[@name='{reaction}']/{{*}}kineticLaw/{{*}}listOfParameters/{{*}}parameter[@id='{parameter}']"
        )
        if len(vs) != 1:
            raise ValueError(
                f"Native parameter missing or duplicated: {reaction}.{parameter}"
            )
        vs[0].set("value", str(float(vs[0].get("value")) * scale))
    if bounded_ph:
        bounded_discriminant(
            root.find(".//{*}reaction[@name='pH_modified']/{*}kineticLaw")
        )
    if not guanosine:
        root.find(".//{*}listOfSpecies/{*}species[@name='GUO']").set(
            "initialAmount", "0"
        )
    return ET.tostring(root, encoding="unicode")


def trace(
    xml_file, multiplier, ph_multiplier, guanosine, destination, bounded_ph=False
):
    import roadrunner

    xml = xml_file.read_text()
    original = guanosine and (multiplier, ph_multiplier) == (1, 1) and not bounded_ph
    model = roadrunner.RoadRunner(
        xml
        if original
        else modify_model(xml, multiplier, ph_multiplier, guanosine, bounded_ph)
    )
    states = {
        x.get("name"): x.get("id")
        for x in ET.fromstring(xml).findall(".//{*}listOfSpecies/{*}species")
    }
    species = [states[n] for n in sorted(COFACTORS)]
    model.integrator.absolute_tolerance = 1e-27
    model.integrator.relative_tolerance = 1e-7
    model.integrator.maximum_num_steps = 60000
    days = TIMES if original else [0, 1, 3, 7, 14, 28]
    # RoadRunner bare species selections return molecule amounts in the original SBML units.
    values = {0: sum(model[s] for s in species)}
    failure = None
    for day in days[1:]:
        try:
            values[day] = float(
                sum(
                    model.simulate(
                        model.model.getTime(), day * 86400, 2, selections=species
                    )[-1]
                )
            )
            if not np.isfinite(values[day]) or values[day] <= 0:
                raise ValueError("Invalid total 2,3-BPG")
        except (RuntimeError, ValueError) as err:
            values.pop(day, None)
            failure = {"day": day, "exception": str(err)[:500]}
            break
    fields = {
        "bounded_ph": bounded_ph,
        "turnover": multiplier,
        "pH_rate": ph_multiplier,
        "guanosine": guanosine,
        "amount": values,
        "failure": failure,
        "sbml_sha256": hashlib.sha256(xml_file.read_bytes()).hexdigest(),
    }
    destination.write_text(json.dumps(fields, allow_nan=False, indent=2) + "\n")


def future_ratio(curves, days, first, last):
    return curves[:, days.index(last)] / curves[:, days.index(first)]


def mechanistic(curves, days, examples, turnovers, center, individual=True):
    prior = -0.5 * np.log2(np.asarray(turnovers) / center) ** 2
    answer = []
    for first, second, future, measured in examples:
        reference = future_ratio(curves, days, first, second)
        weights = softmax(prior - 0.5 * (np.log(measured / reference) / 0.25) ** 2)
        if not individual:
            weights = np.asarray(turnovers) == center
        answer.append(float(weights @ future_ratio(curves, days, second, future)))
    return np.array(answer)


def empirical(examples, historical):
    from sklearn.linear_model import Ridge
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.preprocessing import StandardScaler

    def features(queries):
        return np.array([[b - a, c - b, np.log(r) / (b - a)] for a, b, c, r in queries])

    fields = {
        f"fixed/{x}": np.full(len(examples), x)
        for x in (0, 0.01, 0.025, 0.05, 0.1, 0.2, 0.33, 0.5, 0.67, 0.8, 1)
    }
    x, q = features([row[:4] for row in historical]), features(examples)
    historical_target = np.array([row[4] for row in historical])
    fields["historical_median"] = np.full(len(q), np.median(historical_target))
    for f in (0.25, 0.5, 1, 1.5, 2):
        fields[f"log_rate/{f}"] = np.exp(f * q[:, 1] * q[:, 2])
        fields[f"linear_rate/{f}"] = np.maximum(
            0, 1 + f * q[:, 1] / q[:, 0] * (1 - 1 / np.exp(q[:, 0] * q[:, 2]))
        )
    scale = StandardScaler().fit(x)
    change = np.log(historical_target) / x[:, 1] - x[:, 2]
    models = {"nearest": KNeighborsRegressor(n_neighbors=1), "ridge": Ridge(alpha=1)}
    for name, predictor in models.items():
        predictor.fit(scale.transform(x), change)
        fields[name] = np.exp(
            (q[:, 2] + predictor.predict(scale.transform(q))) * q[:, 1]
        )
    return fields


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("xml", type=Path)
    cli.add_argument("turnover", type=float)
    cli.add_argument("ph_rate", type=float)
    cli.add_argument("guanosine", type=int, choices=[0, 1])
    cli.add_argument("destination", type=Path)
    cli.add_argument("--bounded-ph", action="store_true")
    args = cli.parse_args()
    trace(
        args.xml,
        args.turnover,
        args.ph_rate,
        bool(args.guanosine),
        args.destination,
        args.bounded_ph,
    )
