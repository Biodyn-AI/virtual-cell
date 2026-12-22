"""Reconstruct respiration from a physically truncated original instrument recording."""

import gzip
import io
import xml.etree.ElementTree as ET


def apply_saved_reference(doc):
    """Restore the blank membership in Wave's saved active analytical view."""
    session_text = doc.findtext("SessionData")
    if not session_text:
        raise ValueError("Missing saved Wave session")
    session = ET.fromstring(
        session_text.encode("utf-16")
        if 'encoding="utf-16"' in session_text[:120].lower()
        else session_text
    )
    entries = session.findall(".//Visualizations/XfeKeyValuePair")
    tab = session.findtext(".//SelectedTabIndex")
    if tab is None or not tab.isdigit() or int(tab) >= len(entries):
        raise ValueError("Invalid saved Wave view index")
    view_text = entries[int(tab)].findtext("Value") or ""
    view = ET.fromstring(
        view_text.encode("utf-16")
        if 'encoding="utf-16"' in view_text[:120].lower()
        else view_text
    )
    if (
        view.tag not in ("QuickViewData", "DiagnosticViewData")
        or view.findtext("BackgroundCorrection") != "true"
    ):
        raise ValueError("Unsupported saved Wave background setting")
    selected = {int(x.text) for x in view.findall("WellsInCalculations/int")}
    if not selected or not selected <= set(range(96)):
        raise ValueError("Invalid saved Wave 96-well selection")
    blanks = {}
    for well in doc.findall("Plate/Wells/Well"):
        row, col = int(well.findtext("RowIndex")), int(well.findtext("ColumnIndex"))
        if not (0 <= row < 8 and 0 <= col < 12):
            raise ValueError("Unrecognized physical plate coordinates")
        flag = well.find("ParentGroup/IsBackground")
        if flag is not None and flag.text == "true":
            blanks[12 * row + col] = flag
    kept = set(blanks) & selected
    if not kept:
        raise ValueError("No reference blank in saved Wave view")
    for index in blanks.keys() - kept:
        # Preserve its original group name so the reader still excludes the blank as a sample.
        blanks[index].text = "false"
    return {
        "view": view.tag,
        "tab_index": int(tab),
        "blank_indices": sorted(blanks),
        "selected_blank_indices": sorted(kept),
    }


def restrict_cycles(raw, last, *, saved_reference=False):
    doc = ET.fromstring(gzip.decompress(raw))
    if saved_reference:
        apply_saved_reference(doc)
    source = doc.find("AssayDataSet")
    spans = source.find("RateSpans")
    readings = source.find("PlateTickDataSets")
    if last < 1 or last > len(spans):
        raise ValueError("Invalid native measurement boundary")
    keep = list(spans)[:last]
    intervals = [
        (int(x.findtext("StartTickIndex")), int(x.findtext("EndTickIndex")))
        for x in keep
    ]
    if (
        intervals[0][0] != 0
        or any(b < a for a, b in intervals)
        or any(
            intervals[k][0] != intervals[k - 1][1] + 1 for k in range(1, len(intervals))
        )
    ):
        raise ValueError("Noncontiguous original instrument spans")
    count = intervals[-1][1] + 1
    if count > len(readings):
        raise ValueError("Missing physical ticks")
    del spans[last:]
    del readings[count:]
    retained = 0
    history = source.find("CommandHistory")
    if history is not None:
        for i, row in enumerate(history):
            retained += row.findtext("CommandName") == "Measure"
            if retained == last:
                del history[i + 1 :]
                break
        if retained != last:
            raise ValueError("Native command history cannot confirm acquisition cutoff")
    # The bytes passed to the third-party reader never contain a later measured tick.
    return gzip.compress(
        ET.tostring(doc, encoding="utf-8", xml_declaration=True), mtime=0
    )


def measured_rates(raw, last, *, saved_reference=False, include_unassigned=False):
    """Return original unnormalized OCR, native well position, culture and instrument time."""
    import numpy as np
    import openreadout

    with openreadout.open(
        io.BytesIO(restrict_cycles(raw, last, saved_reference=saved_reference)),
        name="prefix.asyr",
    ) as f:
        tables = {x["name"]: x for x in f.tables}
        if "rates" not in tables:
            return [], {
                "tables": sorted(tables),
                "findings": f.info.get("findings", []),
            }
        desc = tables["rates"]
        cols = {x["name"]: x for x in desc["columns"]}
        if cols["ocr"].get("unit") != "pmol/min":
            raise ValueError("Unexpected native oxygen unit")
        matrix = f.read_table(desc["index"])

        def values(name):
            col = cols[name]
            v = matrix[:, col["index"]]
            labels = col.get("extra", {}).get("categories")
            return np.array(labels)[v.astype(int)] if labels is not None else v

        # The reader uses A2 whereas the instrument's Wave export uses A02.
        group = values("group")
        time_name = next(s for s in ("time_min", "time", "time_minutes") if s in cols)
        records = []
        for well, culture, cycle, minute, amount in zip(
            values("well"),
            group,
            values("measurement"),
            values(time_name),
            values("ocr"),
            strict=True,
        ):
            blank = str(culture).casefold() == "background"
            unassigned = str(culture).casefold() in (
                "",
                "unassigned",
                "unassigned well",
            )
            if (
                not np.isfinite(amount)
                or blank
                or (unassigned and not include_unassigned)
            ):
                continue
            records.append(
                {
                    "well": well[0] + str(int(well[1:])).zfill(2),
                    "culture": str(culture),
                    "cycle": int(cycle),
                    "minute": float(minute),
                    "ocr": float(amount),
                }
            )
        return records, {
            "tables": sorted(tables),
            "returned": len(records),
            "last_raw_cycle": last,
        }
