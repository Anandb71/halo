# Meter reconciliation with Nemotron Nano 4B

## Track

- Track `ft-nemotron`
- Model `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` at `dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f`
- Team lead @Anandb71
- Candidate branch `codex/halo-ft-nemotron-meters-retention-db5`

## What changed and why

Halo SFT teaches Nemotron Nano to return a mask of the source readings that belong in an interval reconciliation. The same deterministic scorer on both sides converts units, checks for conflicting duplicate readings, and returns the integer Wh total with its source IDs when the evidence agrees. The held-out records have separate seeds, dates, and IDs.

The retention curriculum keeps all 384 original training examples and adds 96 scope examples. The added examples balance six contrasts and six prompt layouts.

## Result

Native BF16 results against competition base `db5cca3f2f529557a50dc9c76d116469dfbbdb32` are pending. The evaluator reports exact-mask and exact-reconciliation matches for each seed and scenario.

## How to reproduce

The [native replay instructions](meters/README-native-replay.md#retention-curriculum) cover corpus generation, tokenizer preflight, 120 updates, and matched base and adapter evaluation across 288 development cases.

## What it builds on

The pilot uses the stock Halo SFT entry point, attention-only LoRA, and NVIDIA's public BF16 checkpoint.

## Limits

The experiment covers synthetic interval entries with exact unit conversion. Native training fit, adapter reload, and model quality on the announced base need a GPU run.

## Acknowledgment

- Rules read and accepted by @Anandb71, 2026-12-02
