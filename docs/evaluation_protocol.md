# Protocol, comparability and next reproduction

## What has been verified

The maintained parser extracts configurations and the first reported evaluation block from each of 24 curated log files. Its generated cells match the committed `results.csv`. This is an archive-consistency check. Logs alone cannot prove raw data provenance, training execution or checkpoint identity. Do not describe it as an independent reproduction.

SHA256 comparison finds 20 distinct log contents among those 24 files. Four pairs reuse a baseline across sequential study stages: architecture ResNet-50 / augmentation baseline; augmentation RE+CJ / default learning rate; learning rate 1e-4 / batch 64; and batch 32 / AMSGrad optimizer. These repeats are useful comparison references, not additional independent experiments. Even distinct log contents do not by themselves prove independent random seeds.

`src/eval_metrics.py` implements camera filtering for VeRi and an unfiltered score computation for one VehicleID gallery realization. The public archive's headline scores are VeRi results. Explicit protocol dispatch now prevents applying the camera filter to VehicleID automatically. Relevant ranks 2 and 4 yield AP 0.5 in the unit tests; a small gallery with query-dependent filtering yields a fixed-length CMC without a ragged-array failure.

## Interpretation limits

- The core sequence has a common 10-epoch budget but not every row holds all other settings constant. Read actual height/width, augmentation, batch size and optimizer fields.
- Extended runs use a 30-epoch budget and sometimes different settings; their improvements cannot be attributed to one factor without matched controls.
- The inspected workflow does not create a separate validation selection loop. Repeated comparisons on the same test split make the archive exploratory; a newly added README cannot retroactively repair that design.
- No repeated-seed confidence intervals or variance estimates are supplied.
- Stable tie ordering is now explicit. This and evaluation edge-case fixes apply to future scoring; historical result files have not been rewritten.
- VehicleID's single-shot gallery sampling requires repeated seeded splits for a benchmark comparison. Supporting a dataset loader is not evidence of completed experiments on that dataset.

## Next defensible reproduction

1. Recover exact software versions, model initialization, random seed, split/identity manifests, transforms and checkpoint-to-log hashes. Keep restricted images private.
2. Choose hyperparameters on a validation partition made from training identities; do not tune on the final test set. Freeze the recipe before evaluating test.
3. Evaluate the recovered old checkpoint first if available. Separately label any new training run as a reconstruction; keep the original archive immutable.
4. Run a small protocol fixture, then one declared VeRi configuration. Store outputs under `runs/<new-id>/` and record code revision and resolved arguments.
5. Repeat matched comparisons across multiple seeds within an agreed compute budget. Report mean/dispersion and preserve all failed or negative runs.
6. For a future VehicleID claim, record each gallery sample/seed and aggregate repeated single-shot trials. Do not substitute the VeRi headline table.

Acceptance: a run manifest links code/config/data/checkpoint hashes; query/gallery counts and exclusion rules are explicit; metrics can be recomputed from saved feature/distance outputs; no reference log, table or figure is overwritten. GPU training and dataset access remain prerequisites, not completed maintenance work.
