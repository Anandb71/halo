# Nano metering evidence selection

The model returns one bit per ledger row in display order. A row qualifies when its meter matches and its UTC timestamp is inside the closed reporting window. Both rows in a qualifying duplicate belong in the mask. The existing reconciler converts units, sums distinct readings, selects canonical source IDs, and abstains on conflicting selected duplicates.

The frozen synthetic experiment has 384 training rows and 96 evaluation cases, balanced across the six canonical scenarios. The splits use different seeds, IDs, dates, and layouts. The held-out split has 12 unit-equivalence pairs and four pairs each for duplicate conflicts, window scope, and meter scope. Unit-equivalence and duplicate-conflict pairs preserve the mask. Changing the window or meter changes the mask. Tests compare normalized facts and source IDs with the preceding curriculum to verify split isolation.

Run these commands from the checkout with the pinned native Nano 4B environment.

~~~bash
work=/tmp/halo-meter-evidence
python -B competition/meters/evidence_mask.py generate "$work"
python -B competition/meters/evidence_mask.py preflight "$work"
python scripts/training/sft.py competition/meters/nano4b-evidence-lora.yaml
python -B competition/meters/evidence_mask.py predict "$work" "$work/base.jsonl"
python -B competition/meters/evidence_mask.py predict "$work" "$work/adapter.jsonl" \
  --adapter "$work/checkpoints/checkpoint-96"
python -B competition/meters/evidence_mask.py score "$work" "$work/base.jsonl"
python -B competition/meters/evidence_mask.py score "$work" "$work/adapter.jsonl"
~~~

The recipe uses the same BF16 SDPA and rank-16 attention LoRA as the earlier run, with a 512-token context and 96 updates at accumulation four. The pinned tokenizer measured at most 345 training tokens and 356 evaluation tokens including the eight-token completion budget. Both inference sides use the same native greedy generator. The prediction command reads the input file and saves one raw response per ID. Scoring opens the sealed gold separately.

Use full-mask exact and paired exact as the primary measurements. The secondary measurement runs the original scorer on the reconciled selected rows. Wrong-length masks, nonbinary responses, and selections outside the requested scope count as invalid downstream. Omitting an agreeing duplicate can still preserve the canonical result when the chosen ID is correct. Report both measurements to distinguish complete evidence selection from a correct final total.

| Frozen file | SHA-256 |
| --- | --- |
| `train.jsonl` | `4e1b3b2277395e0563f18743af3a2c4929f3bcfe21fac9181a1cbd1681e06fce` |
| `eval_inputs.jsonl` | `df4788869719a666da1bf9fe625e453e43a557ec9a15d2481fcb919e4e8b3193` |
| `eval_gold.jsonl` | `2e9c1e34b9b8b2ebc81a2d9328a822f4d19cfcea2968fc5620ab27a9517ad9f0` |
| `manifest.json` | `5e62fc7b9448c882b9c27d218eb8dd3247be2a5a2b2f9f601f7c13e0468b8bb3` |
