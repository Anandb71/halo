# Nano 4B metering curriculum

The model still returns an exact integer Wh total and the sorted canonical source IDs. An in-scope conflict still requires `null` and an empty list. A complete empty window returns zero. Every target comes from the existing reconciliation oracle, and the strict model score uses the existing parser.

| Split | Ordinary cases | Unit-equivalence cases | Scope and conflict cases |
| --- | ---: | ---: | ---: |
| Train | 192 | 96 | 96 |
| Held-out | 48 | 24 | 24 |

Each split is balanced across the six original scenarios. Unit pairs switch one displayed reading between physically equivalent Wh and kWh. Other pairs change a matching duplicate by one Wh, move closed bounds away from the endpoints, or introduce a conflict outside the selected window. The pairs retain the source records and IDs wherever the changed fact allows.

```bash
python -B competition/meters/curriculum.py generate /tmp/halo-meter-curriculum
python -B competition/meters/evaluate.py /tmp/halo-meter-curriculum --preflight
python scripts/training/sft.py competition/meters/nano4b-curriculum-lora.yaml
python -B competition/meters/evaluate.py /tmp/halo-meter-curriculum /tmp/halo-meter-curriculum/base.jsonl
python -B competition/meters/evaluate.py /tmp/halo-meter-curriculum /tmp/halo-meter-curriculum/adapter.jsonl \
  --adapter /tmp/halo-meter-curriculum/checkpoints/checkpoint-96
python -B competition/meters/curriculum.py score /tmp/halo-meter-curriculum /tmp/halo-meter-curriculum/base.jsonl
python -B competition/meters/curriculum.py score /tmp/halo-meter-curriculum /tmp/halo-meter-curriculum/adapter.jsonl
```

The stock recipe targets native BF16 SDPA on one H100 with rank-16 attention LoRA, a 512-token context, batch one, and 96 optimizer updates with accumulation four. The 5% internal split means those 384 microbatches may repeat training rows. The pinned tokenizer preflight measured at most 459 tokens per training row and 498 tokens for the longest evaluation prompt plus the 80-token completion budget. A local NF4 run should preflight at the same context and use the same quantization for both inference sides.

Before evaluation, freeze `manifest.json` and the three data files it fingerprints. Training and held-out groups use different seeds, dates, namespaces, and prompt layouts. The generator checks split isolation after normalizing away display units, source IDs, meter aliases, dates, and row order. The evaluator runs from input prompts and opens gold only after the completions are saved. Compare strict exact answers and the paired diagnostics using the same frozen cases for both model sides.
