# Native BF16 Nano evidence replay

Run from a clean checkout of this companion ref in the stock Halo training environment. Choose a new or empty writable scratch directory outside the checkout and expose one eligible H100, H200, B200, B300, or RTX PRO 6000.

~~~bash
python -B competition/meters/replay_bf16.py /mnt/halo-scratch/nano-evidence-bf16
~~~

The command verifies the pinned evidence source and stock trainer, regenerates the exact 384/96 split, and checks the Nano chat template and token budget. It uses separate processes for base inference, a 96-step stock SFT job, and inference from the saved rank-16 adapter. Both inference processes use native BF16 SDPA, batch size one, and greedy completions of at most eight tokens. The command enforces a 30-minute deadline.

Scratch contains the frozen data, effective recipe, raw responses, two score reports, checkpoint-96, stage logs, and provenance with source, data, output, and checkpoint SHA-256 values and elapsed times. The score reports preserve both the model-only mask measurement and the canonical reconciliation measurement.

The prior RTX 3050 evaluation used NF4. A native BF16 result on eligible hardware is pending. CPU fixtures verify the command's artifact and scoring flow.

## Retention curriculum

~~~bash
python -B competition/meters/replay_bf16.py --retention /mnt/halo-scratch/nano-retention-bf16
~~~

The retention profile reproduces the frozen 480-row training JSONL and the three development splits used to evaluate the mixed curriculum. To regenerate the corpus without a model, run `python -B competition/meters/retention_corpus.py /tmp/nano-retention-corpus`. The training SHA-256 is `91e9a2f4eaa6f632327a2a60858daaac23bd7c05be13b7c200630d18b6f6b17f`.

The stock trainer receives the evidence recipe with 120 optimizer updates and a save at step 120. The model is native BF16 with SDPA and an attention-only rank-16 adapter. The base and adapter processes each use the same 288 cases from seeds `29581`, `176813`, and `190081`. The fourth holdout remains separate. Scratch includes the mixed-corpus manifest, both raw prediction files, their scores, the effective recipe, and `checkpoints/checkpoint-120`. The RTX PRO 6000 run measured **49/288 → 210/288** exact reconciliations in **254.861 seconds**, including **90.385 seconds** in the trainer stage. [Run evidence](results/nano-retention-rtx6000.json)

## Retrain from frozen files

The [stock training command](stock_retrain.sh) can run from the unmodified Halo base checkout when its shell body is passed inline. Set `HALO_NANO_DATASET_REPO` and `HALO_NANO_DATASET_COMMIT` to the public dataset and its exact 40-character commit. The command downloads `train.jsonl` and `halo-sft.yaml` anonymously, verifies the archived hashes, sets the local input and output paths, and calls the stock SFT entry point. The direct download-and-train command passed offline staging and stock config checks. Its complete cold wall time is pending a live run with the published dataset.

## Fresh native holdout

One RTX PRO 6000 evaluated the same saved checkpoint on 96 fresh synthetic cases at sealed seed `407119`. Exact reconciliation improved from **14/48 to 35/48** on the prespecified three-to-five-reading cases and from **4/48 to 19/48** on the six-reading stress cases. Across all 96 cases, 38 improved and two regressed. Missed conflicts rose from two to three across 16 true conflicts. The separate BF16 evaluation took 131.460 seconds and performed zero training updates. [Holdout results and fingerprints](results/nano-holdout407119-rtx6000.json)

## Evaluate an existing model

From the checkout root in the stock Halo image, use a new scratch directory for each side.

~~~bash
PYTHONPATH="$PWD" python -B competition/meters/eval_bf16_holdouts.py /mnt/halo-scratch/nano-base
PYTHONPATH="$PWD" python -B competition/meters/eval_bf16_holdouts.py /mnt/halo-scratch/nano-adapter \
  --adapter /mnt/halo-scratch/nano-evidence-bf16/checkpoints/checkpoint-96
~~~

Each invocation loads one native BF16 model and evaluates seeds `29581`, `176813` and `190081`. It verifies the frozen corpus hashes and single-GPU type, then saves verbatim predictions, full metrics per seed, and `report.json` with the 288-case aggregate and input, output and adapter hashes. Compare both sides on the same hardware and runtime. The report describes an evaluation of one checkpoint across three held-out splits. The checkpoint's training conditions and any separate training-repeat requirement need their own evidence.
