"""Read the project snapshot from stdin, leaving no data files on the compute node."""

import io
import json
import sys
import tarfile
import types

import numpy as np
import pandas as pd


def run():
    tables = []
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|*") as archive:
        for member in archive:
            raw = archive.extractfile(member).read()
            if member.name.endswith(".py"):
                name = member.name[:-3]
                module = types.ModuleType(name)
                sys.modules[name] = module
                # Only the three explicitly bundled, local scientific modules are dispatched.
                if name not in {
                    "repeat_erk_pulse_kinetics",
                    "repeat_erk_pulse_benchmarks",
                    "repeat_erk_endpoint_history",
                }:
                    raise ValueError(f"Unexpected project module {name}")
                exec(compile(raw, member.name, "exec"), module.__dict__)  # noqa: S102
            elif member.name == "split.json":
                design = json.loads(raw)
            else:
                tables.append(
                    pd.read_csv(
                        io.BytesIO(raw),
                        compression="gzip",
                        float_precision="round_trip",
                    )
                )
    from repeat_erk_endpoint_history import model_fields
    from repeat_erk_pulse_benchmarks import compact_context

    roster = pd.concat(tables, ignore_index=True)
    del tables
    if roster.loc[roster.role.eq("held"), "response"].notna().any():
        raise ValueError("Receiving targets must remain masked")
    if design["mode"] == "historical":
        roster = roster.loc[roster.role.eq("calibration")].copy()
        late = roster.minute.eq(roster.field.map(design["last"]))
        roster.loc[late, "role"] = "held"
    source = roster.loc[roster.role.eq("calibration")]
    query = roster.loc[roster.role.eq("held")].copy()
    truth = query.response.to_numpy(copy=True)
    query["response"] = np.nan
    del roster
    fitting_ids = None
    if design["mode"] == "matched_context":
        measured = source[source.response.notna()]
        fitting_ids = set(measured.id.iloc[compact_context(measured, 4096)])
    issued = model_fields(source, query, fitting_ids)
    labels = sorted(issued)
    info = {"history_count": query.history_count.to_numpy()}
    if fitting_ids is not None:
        info["train_ids"] = np.array(sorted(fitting_ids), str)
    if design["mode"] == "historical":
        info.update(
            response=truth,
            **{
                c: query[c].to_numpy(str)
                for c in ("field", "acquisition", "site", "minute")
            },
        )
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        ids=query.id.to_numpy(str),
        names=np.array(labels, str),
        values=np.column_stack([issued[k] for k in labels]),
        **info,
    )
    sys.stdout.buffer.write(buf.getvalue())


if __name__ == "__main__":
    run()
