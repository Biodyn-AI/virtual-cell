"""Reconstruct the first-sister decision and preserve censoring on original human cell movies."""
import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
ADULT = "Paris_Donada_19706438.zip"
CORD = "41467_2026_75250_MOESM3_ESM.xlsx"
YALE = "41598_2022_19013_MOESM3_ESM.xlsx"
CUTOFFS = dict(zip(("Exp_0017", "Exp_0019", "Exp_0021", "Exp_0035", "Exp_0045",
                     "Exp_0047", "Exp_0063", "Exp_0064"), (96, 113, 104, 106, 96, 105, 107, 96)))
TECHNICAL = {"11082018_sp6_MkP": "development_markup", "11262018_sp61_ErP": "preexisting_frame_conflict",
             "11262018_sp65_ErP": "preexisting_hour_conflict", "07022020_sp20": "preexisting_hour_conflict"}


def sha(path):
    with path.open("rb") as source:
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def worksheet(original, name, columns):
    """Read typed XML cells to keep native hours, missing markers and text identifiers distinct."""
    with zipfile.ZipFile(original) as book:
        names = ET.fromstring(book.read("xl/workbook.xml"))
        sheet = next(s for s in names.iter(NS + "sheet") if s.get("name") == name)
        rel = ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))
        part = next(r.get("Target") for r in rel if r.get("Id") == sheet.get(REL))
        part = part.lstrip("/") if part.startswith("/") else "xl/" + part
        strings = ["".join(k.itertext()) for k in ET.fromstring(book.read("xl/sharedStrings.xml"))]
        with book.open(part) as stream:
            for _, row in ET.iterparse(stream, events=("end",)):
                if row.tag != NS + "row":
                    continue
                actual = {"row": int(row.get("r"))}
                for cell in row.findall(NS + "c"):
                    column = cell.get("r").rstrip("0123456789")
                    if column not in columns:
                        continue
                    value = cell.findtext(NS + "v")
                    if value is not None:
                        if cell.get("t") == "s":
                            actual[column] = strings[int(value)]
                        elif cell.get("t") in ("str", "e"):
                            actual[column] = value
                        else:
                            actual[column] = float(value)
                row.clear()
                if actual["row"] > 1:
                    yield actual


def number(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def division_landmark(birth, branch1, branch2, prefix_only=False):
    if not number(birth) or birth < 0:
        return "absent_founder_division", {}, {}
    seen = [b for b in (branch1, branch2) if b[1]]
    if not seen:
        return "no_first_sister_division", {}, {}
    if any(b[0] <= birth for b in seen):
        return "nonpositive_daughter_clock", {}, {}
    first = min(seen, key=lambda b: b[0])
    other = branch2 if first is branch1 else branch1
    if other[1] and abs(other[0] - first[0]) < 1e-8:
        return "both_already_divided", {}, {}
    if other[0] < first[0] - 1e-8:
        return "other_record_ended", {}, {}
    early = {"age": first[0] - birth, "birth_hour": birth, "decision_hour": first[0], "frame_h": first[2]}
    if prefix_only:
        return "issued", early, {}
    target = {"event": bool(other[1]), "wait": max(0.0, other[0] - first[0]), "at_cutoff": False}
    return "issued", early, target


def paris_family(row, cutoff, cutoff_as_event=False, prefix_only=False):
    clocks = [row.get(k) for k in ("D", "E")]
    branches = []
    for value in clocks:
        event = number(value) and 0 < value < cutoff + (1e-8 if cutoff_as_event else 0)
        branches.append((float(value) if event else float(cutoff), event, 2.0))
    status, early, target = division_landmark(row.get("C"), *branches, prefix_only=prefix_only)
    if status == "issued" and not prefix_only:
        target["at_cutoff"] = any(number(value) and abs(value - cutoff) < 1e-8 for value in clocks)
    return status, early, target


def yale_family(family, prefix_only=False):
    mom = [r for r in family if r["D"] == 1]
    sisters = [r for r in family if r["D"] == 2]
    if len(mom) != 1 or len(sisters) != 2:
        return "invalid_founder_or_sister_ID", {}, {}
    observed_birth = {(r.get("P"), r.get("AM")) for r in sisters}
    if len(observed_birth) != 1:
        return "different_sister_births", {}, {}
    birth_frame, birth = observed_birth.pop()
    mother = mom[0]
    if (not all(number(x) for x in (birth_frame, birth, mother.get("Q"), mother.get("AN")))
            or birth_frame != mother["Q"] + 1 or not 0 < birth - mother["AN"] <= 2.02):
        return "unverified_birth_clock", {}, {}

    grandchildren = defaultdict(list)
    for r in family:
        if r["D"] == 3 and number(r.get("P")):
            grandchildren[r["P"]].append(r.get("AM"))
    # The original six indicator columns mark the observed daughters' two fates.
    # A mother with two marked daughters must also have both new tracks on its next native frame.
    declared = [any((r.get(k) or 0) > 0 for k in ("BJ", "BK", "BL"))
                and any((r.get(k) or 0) > 0 for k in ("BT", "BU", "BV")) for r in sisters]
    frames = [r.get("Q") for r in sisters]
    if not all(number(frame) and frame >= birth_frame for frame in frames):
        return "unverified_sister_record", {}, {}
    split_frames = [
        frame + 1 if positive and len(grandchildren[frame + 1]) ==
        2 * sum(p and f == frame for f, p in zip(frames, declared)) else None
        for frame, positive in zip(frames, declared)
    ]
    if all(frame is None for frame in split_frames):
        return "no_first_sister_division", {}, {}
    if split_frames[0] == split_frames[1]:
        return "both_already_divided", {}, {}
    first_i = min((i for i in (0, 1) if split_frames[i] is not None), key=split_frames.__getitem__)
    first_frame = split_frames[first_i]
    other_i = 1 - first_i

    def witnessed_time(i):
        readings = grandchildren[split_frames[i]]
        last = sisters[i].get("AN")
        if not (all(number(t) for t in readings) and number(last)
                and max(readings) - min(readings) < 0.02 and 0 < max(readings) - last <= 2.02):
            return None
        return max(readings), True, max(readings) - last

    first = witnessed_time(first_i)
    if first is None or first[0] <= birth:
        return "unverified_first_decision_clock", {}, {}
    if frames[other_i] < first_frame:
        return "other_record_ended", {}, {}
    # Reaching this frame proves the second sister was still recorded. Its later
    # fate, next frame time and duration are opened only by the authorized release.
    conservative = (first[0], False, 0)
    if prefix_only:
        return division_landmark(birth, first, conservative, prefix_only=True)
    split = witnessed_time(other_i) if split_frames[other_i] is not None else None
    if split is not None and split[0] > first[0]:
        return division_landmark(birth, first, split)
    last = sisters[other_i].get("AN")
    censor = last if number(last) and last >= first[0] else first[0]
    return division_landmark(birth, first, (censor, False, 0))



def development_lifetimes(row, cutoff=90):
    birth = row.get("C")
    if not number(birth) or not 0 < birth < cutoff:
        return None
    pairs = []
    for value in (row.get("D"), row.get("E")):
        if number(value) and 0 < value <= birth:
            return None
        observed = number(value) and birth < value < cutoff
        pairs.extend(((value if observed else cutoff) - birth, int(observed)))
    return tuple(pairs)


def cord_pairs(original):
    """Provide the same complete, censored and tied training sister lifetimes to all methods."""
    rows = [r for r in worksheet(original, "Fig1b-d-f-g_S2a-d-g-j_S3d-g", set("ABCDEK"))
            if str(r.get("K", ""))[4:].isdigit()]
    keys = Counter((r.get("K"), r.get("A"), r.get("B")) for r in rows)
    for row in rows:
        key = (row["K"], row.get("A"), row.get("B"))
        ends = development_lifetimes(row)
        if keys[key] == 1 and ends is not None:
            yield dict(zip(("t1", "e1", "t2", "e2"), ends), group=key[0], state=key[1],
                       id=f"Paris cord/{key[0]}/{key[1]}/{key[2]}/row{row['row']}", birth_hour=row["C"])


def candidates(raw, held=False):
    for site, sheet, source in (("Paris cord", "Fig1b-d-f-g_S2a-d-g-j_S3d-g", raw / CORD),
                                 ("Paris adult", "Incucyte", raw / ADULT)):
        if site == "Paris adult":
            with zipfile.ZipFile(source) as outer:
                source = io.BytesIO(outer.read(next(n for n in outer.namelist() if n.endswith(".xlsx"))))
        records = [r for r in worksheet(source, sheet, set("ABCDEK"))
                   if str(r.get("K", "")).startswith("Exp_") and str(r["K"])[4:].isdigit()]
        keys = Counter((r.get("K"), r.get("A"), r.get("B")) for r in records)
        for r in records:
            group, state, well = r["K"], r.get("A"), r.get("B")
            key = f"{site}/{group}/{state}/{well}/row{r['row']}"
            if keys[group, state, well] > 1:
                yield (key, site, group, state, "ambiguous_duplicate_key", {}, {}, {})
                continue
            cutoff = 90 if site == "Paris cord" else CUTOFFS[group]
            prefix = site != "Paris cord" and not held
            status, feature, outcome = paris_family(r, cutoff, prefix_only=prefix)
            alternate = {} if prefix else paris_family(r, cutoff, cutoff_as_event=True)[2]
            yield key, site, group, state, status, feature, outcome, alternate

    movies = defaultdict(list)
    for r in worksheet(raw / YALE, "Master Sheet", {"A", "B", "C", "D", "P", "Q", "AM", "AN",
                                                   "BJ", "BK", "BL", "BT", "BU", "BV"}):
        if r.get("D") in (1, 2, 3):
            movies[r["B"]].append(r)
    for movie, family in sorted(movies.items()):
        status, feature, outcome = yale_family(family, prefix_only=not held)
        if movie in TECHNICAL:
            status = TECHNICAL[movie]
        yield "Yale/" + movie, "Yale", movie[:8], family[0]["A"], status, feature, outcome, outcome


def write_csv(path, columns, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def project(folder, raw, mode, authorized=None):
    registration = json.loads((folder / "source_registration.json").read_text())
    for name in (ADULT, CORD, YALE):
        expected = [digest for path, digest in registration["files"].items() if path.endswith("/" + name)]
        if expected != [sha(raw / name)]:
            raise ValueError(f"Original source differs: {name}")
    if mode == "held":
        from repeat_hspc_sister_seal import validate
        validate(folder, authorized)
    ledger, issued, training, held = [], [], [], []
    for key, site, group, state, status, feature, outcome, alternate in candidates(raw, held=mode == "held"):
        identity = {"id": key, "site": site, "group": group, "state": state}
        ledger.append({**identity, "status": status})
        if status != "issued":
            continue
        record = {**identity, **feature}
        if site != "Paris cord":
            issued.append(record)
            if mode != "held":
                continue
        observation = {"id": key, "event": int(outcome["event"]), "wait": outcome["wait"],
                       "at_cutoff": int(outcome["at_cutoff"]), "alt_event": int(alternate.get("event", outcome["event"])),
                       "alt_wait": alternate.get("wait", outcome["wait"])}
        if site == "Paris cord":
            training.append({**record, **observation})
        else:
            held.append(observation)
    info = ["id", "site", "group", "state"]
    inputs = [*info, "age", "birth_hour", "decision_hour", "frame_h"]
    target = ["event", "wait", "at_cutoff", "alt_event", "alt_wait"]
    if mode == "early":
        write_csv(folder / "source/ledger.csv", [*info, "status"], ledger)
        write_csv(folder / "source/early.csv", inputs, issued)
        write_csv(folder / "source/cord_development.csv", [*inputs, *target], training)
        write_csv(folder / "source/cord_pair_lifetimes.csv", ["id","group","state","birth_hour","t1","e1","t2","e2"], cord_pairs(raw / CORD))
        records = {name: sha(folder / "source" / name) for name in ("early.csv", "ledger.csv","cord_development.csv", "cord_pair_lifetimes.csv")}
    else:
        with (folder / "source/early.csv").open() as source:
            if [r["id"] for r in csv.DictReader(source)] != [r["id"] for r in held]:
                raise ValueError("Held receiving roster changed")
        write_csv(folder / "source/held.csv", ["id", *target], held)
        records = {"held.csv": sha(folder / "source/held.csv"), "joint_seal_sha256": authorized}
    receipt = {"source_registration_sha256": sha(folder / "source_registration.json"),
               "projector_sha256": sha(Path(__file__)), "files": records}
    (folder / "source" / (mode + "_receipt.json")).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(mode, dict(Counter(r["site"] for r in issued)), "cord training", len(training), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("raw", type=Path)
    parser.add_argument("mode", choices=("early", "held"))
    parser.add_argument("--authorized")
    args = parser.parse_args()
    project(args.folder, args.raw, args.mode, args.authorized)
