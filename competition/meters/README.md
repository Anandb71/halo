# Meter reconciliation with Nemotron Nano 4B

Reconcile declared interval energy for one meter over a closed UTC reporting window. The task uses synthetic records with exact `Wh` and `kWh` values. Equal duplicates count once and retain the lowest source ID. Conflicting duplicates inside the selected window require abstention. A valid empty window returns a total of zero. Each response carries the computed integer total and the exact IDs behind it.

The deterministic generator makes 384 training cases and 96 evaluation cases with separate seeds, dates, case IDs, source IDs, and prompt layouts. Six equally sized scenarios cover mixed units, closed boundaries, equal duplicates, conflicting duplicates, empty windows, and irrelevant conflicts. The scorer reports joint exact match, format failures, false abstentions, missed conflicts, and an always-abstain baseline. The baseline gets 16 of 96 cases by construction. Base and adapter metrics are pending.

## Offline checks

```bash
python -B -m unittest discover -s competition/meters -v
python competition/meters/meters.py generate /tmp/halo-meter-reconciliation
python competition/meters/meters.py oracle /tmp/halo-meter-reconciliation /tmp/halo-meter-reconciliation/oracle.jsonl
python competition/meters/meters.py score /tmp/halo-meter-reconciliation /tmp/halo-meter-reconciliation/oracle.jsonl
```

Each generation and prediction command expects fresh output paths. Model evaluation writes raw predictions before the scorer reads gold.

## Native tokenizer and config preflight

The evaluator uses NVIDIA's ungated `NVIDIA-Nemotron-3-Nano-4B-BF16` at `dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f`. Its 42-layer text model uses Mamba, dense MLP, and attention blocks. Run from the repository root with Halo's pinned Transformers 5.24.1. The command reads the pinned config and tokenizer files without loading weights. It checks the native config path with remote custom code disabled, the 1,024-token budget, and matching training and inference prefixes on the corpus. Set `HF_HUB_OFFLINE=1` when those six metadata files are already cached. [Pinned NVIDIA checkpoint](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16/tree/dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f)

```bash
export PYTHONPATH="$PWD"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
corpus=/tmp/halo-meter-reconciliation
python competition/meters/meters.py generate "$corpus" &&
  python competition/meters/evaluate.py "$corpus" --preflight
```

The stock template and tokenizer share `<|im_end|>` (ID 11) as the completion terminator. Both evaluations stop on either that terminator or the checkpoint's declared generation EOS (ID 2).

The offline metadata preflight passed on all 384 training and 96 held-out cases with this revision. The longest training example used 457 tokens. The largest held-out prompt and 80-token answer allowance together used 482. A shape-only native model check found all 16 attention projections before any weights were loaded.

## Single-GPU pilot

Use a single H100 with the pinned Halo Hopper 1.3.0 image. The BF16 checkpoint weight file is 7.95 GB. GPU fit, correct weight loading, runtime, and quality are pending. The two-step startup must load the native checkpoint, report finite loss, and save an attention adapter before the longer pilot.

The stock Halo SFT recipe uses BF16 SDPA, rank-16 LoRA on the four attention projections, a 1,024-token cap, batch one, reentrant gradient checkpointing, and gradient accumulation of four. Expert grouping is disabled for this dense model.

```bash
export PYTHONPATH="$PWD"
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
corpus=/tmp/halo-meter-reconciliation
recipe=competition/meters/nano4b-attention-lora.yaml
python competition/meters/evaluate.py "$corpus" --preflight &&
  python scripts/training/sft.py "$recipe" --max_steps=2 --save_steps=2 --warmup_steps=0 \
    --output_dir="$corpus/smoke"
```

After both startup steps report finite loss and `smoke/checkpoint-2/adapter_model.safetensors` exists, run the pilot and matched evaluation. Check the saved adapter base and revision before the full comparison.

```bash
python scripts/training/sft.py "$recipe" &&
  python competition/meters/evaluate.py "$corpus" "$corpus/base.jsonl" &&
  python competition/meters/evaluate.py "$corpus" "$corpus/adapter.jsonl" \
    --adapter "$corpus/checkpoints/checkpoint-16"
```

Both evaluations load the same pinned native model through the Halo loader. They use the same 96 prompts, greedy batch-one decoding, the empty thinking prefix from the stock chat template, and an 80-token answer cap.
