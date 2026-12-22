# Contributing to Virtual Cell

Report numerical issues with the commit, Python version, platform, exact model variant, units, minimal synthetic input, expected result and observed result. Exclude identifying measurements, access tokens, logs containing credentials and restricted files.

Use a branch for each change. Add a test that fails for the original behavior. For numerical work, compare a small instance to an independent implementation or a known limiting case. Test nonfinite inputs, mismatched labels and the relevant null perturbation. Use absolute and relative tolerances appropriate to the units. State any change to the model's scientific assumptions.

Run the portable suite and the [named scientific checks](benchmarks/check.py) before opening a change. If an archive-dependent test cannot run, state the missing inputs. Keep results from changed estimators separate from pre-existing forecast receipts. Regenerate the file inventory with `python benchmarks/catalog.py` after changing indexed files.

A proposed benchmark should state the prediction clock, target, eligible observations, unit of independence, model choices and baseline set before evaluation. Keep earlier data exposure visible. Report negative outcomes and all originally specified panels. A model fitted using measured recipient outcomes belongs in a separate comparison from a source-only fit.
