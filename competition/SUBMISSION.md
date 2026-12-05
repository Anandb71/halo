# Meter reconciliation with Nemotron Nano 4B

Final branch: [`codex/halo-ft-nemotron-retention`](https://github.com/Anandb71/halo/tree/codex/halo-ft-nemotron-retention).

## Track

Track `ft-nemotron`. Team lead @Anandb71. Measured source `cc5b6859b81303c15bea6e11808575ec75774b19` on `codex/halo-ft-nemotron-meters-retention-db5`.

## What changed

Halo SFT trains Nemotron Nano to emit a bit mask of readings that belong to a requested meter and closed time window. The same deterministic reconciler uses each model's mask to convert units, identify duplicate conflicts, and return the integer Wh total and source IDs. The training corpus retains all 384 original examples and adds 96 balanced scope examples covering six contrasts and six layouts. The mixed corpus seed is `107027`.

## Result

Strict reconciliation exact match rose from **49/288 (17.01%) to 210/288 (72.92%)**. Exact model masks rose from **37/288 to 202/288**. Both arms used native BF16 SDPA, batch one, greedy decoding, a 512-token context cap, and at most 8 new tokens. Halo trained one attention-only rank-16 LoRA for 120 updates with seed `42`, microbatch one, and accumulation four, then reloaded the checkpoint for the matched evaluation.

| Frozen evaluation seed | Reconciliation exact, base → adapter | Mask exact, base → adapter |
| --- | ---: | ---: |
| `29581` | 19 → 68 / 96 | 15 → 65 / 96 |
| `176813` | 11 → 73 / 96 | 9 → 72 / 96 |
| `190081` | 19 → 69 / 96 | 13 → 65 / 96 |

Out-of-scope masks fell from 185 to 41. Invalid masks rose from 4 to 6, and each arm missed 7 of 48 true conflicts. [Audited paired scores and fingerprints](meters/results/nano-retention-rtx6000.json)

A fresh synthetic native holdout improved from **18 to 54 exact out of 96**, with numeric answers on conflicts rising from two to three of 16. A separate sealed test of UTC rollover improved from **9 to 50 exact out of 96**, including **3 to 24** across the 48 cases that cross midnight. Both models gave numeric answers on six of 16 conflicting cases. [Fresh holdout evidence](meters/results/nano-holdout407119-rtx6000.json) · [UTC rollover evidence](meters/results/nano-midnight-bf16.json)

The laptop NF4 check improved from **3 to 37 exact out of 96**. An optional reviewer kept the exact proposals and routed all other adapter responses on these complete synthetic records. [Laptop evidence](meters/results/nano-midnight-nf4.json) · [Reviewer audit](meters/results/nano-midnight-review-audit.json)

## Stock retraining check

A separate RTX job trained for 120 updates with the same staged corpus and seed 42, then scored the base and fresh adapter on the same 288 prompts. It reproduced the base replies byte for byte. Exact reconciliation rose from **49 to 208/288**, and exact masks rose from **37 to 200/288**. Missed conflicts rose from **7 to 8/48**. The original adapter remains selected at **210/288** reconciliations and **202/288** masks. The trainer took 99.887493 seconds and the worker took 287.647208 seconds including model fetch and both evaluation arms. [Stock retraining proof](meters/results/nano-stock-retrain-rtx6000.json)

## How to reproduce

The archived recipe preserves the measured training settings. The manifest command fetches the pinned public corpus from an empty cache. [120-update recipe](meters/nano4b-retention-120-measured.yaml) · [Reproduction commands](submission.yaml)

From a clean checkout of the measured source, use the stock Halo Blackwell 1.3.0 image on one RTX PRO 6000 with fresh scratch outside the checkout.

```bash
python -B competition/meters/replay_bf16.py --retention "$(mktemp -d)"
```

The replay regenerates the training and evaluation files, runs the pinned tokenizer preflight, materializes the 120-step recipe, and calls stock `scripts/training/sft.py`. It saves paired raw predictions and scores plus `checkpoints/checkpoint-120`. [Reproduction commands](submission.yaml)

For evaluation alone, run from the review checkout root inside the same pinned Halo environment. These are separate base and adapter invocations with independent scratch directories. Set `HALO_ADAPTER_PATH` to the local adapter directory before running the second command.

```bash
python -B competition/meters/retention_eval.py evaluate "$(mktemp -d)"
python -B competition/meters/retention_eval.py evaluate "$(mktemp -d)" --adapter "$HALO_ADAPTER_PATH"
```

Each invocation loads one model and scores the same 288 frozen prompts. It binds the exact 480 training rows to the three scoring manifests and writes raw replies and `report.json`. An offline replay reproduced both archived worker score records and found zero shared normalized packets or one-reading neighbors across training and evaluation. [Evaluator](meters/retention_eval.py) · [Corpus audit and archived score replay](meters/results/nano-retention-eval-provenance.json)

## Platforms used

One AWS EC2 `g7e.2xlarge` supplied the RTX PRO 6000 Blackwell Server Edition. The clean replay took **254.861 seconds** from device preflight through both scores, including **90.385 seconds** for the trainer stage. VM setup and image pulling are outside that timer. [Measured timing and image digest](meters/results/nano-retention-rtx6000.json)

The separate anonymous stock command used one sponsored RTX PRO 6000, fetched the public dataset and model from empty caches, and saved checkpoint 120 in **121.364 seconds**. [Anonymous cold timing proof](meters/results/nano-public-cold-proof.json)

The console excerpts record startup for the original replay and checkpoint completion for the anonymous command. [Paired replay startup log](meters/results/logs/nano-native-retention-startup.log) · [Anonymous cold command log](meters/results/logs/nano-public-cold.log)

## What it builds on

The recipe uses stock Halo SFT and NVIDIA's public BF16 release at revision `dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f`. [Pinned NVIDIA checkpoint](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16/tree/dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f)

## Limits

The three synthetic evaluation splits were held out from training and used for curriculum development. They share a single trained checkpoint. The supplemental native evaluations use synthetic data and the same checkpoint. The rollover changes both the UTC date boundary and absolute clock time. The optional reviewer assumes complete normalized records. Variation across training seeds and performance on real meter data remain unmeasured.

## Acknowledgment

Rules read and accepted by @Anandb71 on 2026-12-02.
