# Bilingual procurement document linkage

Given a target invoice ID and synthetic records from one supplier, the model extracts the invoice, linked purchase order, and linked goods receipt. The receipt must match the invoice's order reference and item code. Each input includes one receipt with the wrong order and one with the wrong item. A receipt for zero units retains its ID and quantity. A missing matching receipt is `null`. Responses contain document IDs and integer quantities, plus unit prices in cents for the invoice and order.

The generator balances English and French across missing, zero, and positive receipts. Training uses cards and a register. Evaluation uses grids and dispatch prose. The split validator checks case IDs, semantic fact fingerprints, normalized prompts, and layout families. Inference reads `eval_inputs.jsonl` before opening any gold or training rows. Use `--predictions-only` to run with just the inputs and score saved completions separately with `score.py`.

## Reproduce the pilot

Run in the Halo Hopper 1.3.0 image on one H100 with a writable `/mnt/halo-procurement` scratch directory.

```bash
python competition/linkage/generate.py /mnt/halo-procurement \
  --train-count 384 --eval-count 96 --train-seed 42001 --eval-seed 73111
python scripts/training/sft.py competition/linkage/ministral-lora.yaml --attn_implementation=sdpa
python competition/linkage/evaluate.py /mnt/halo-procurement /mnt/halo-procurement/base.jsonl
python competition/linkage/evaluate.py /mnt/halo-procurement /mnt/halo-procurement/adapter.jsonl \
  --adapter /mnt/halo-procurement/checkpoints/checkpoint-64
```

For the two-step startup and reload check, add `--max_steps=2 --save_steps=2 --warmup_steps=0` to training and evaluate `checkpoint-2`. The 64-step recipe uses one training example per device batch, gradient accumulation of four, and completion-only masking at `[/INST]`. Inference uses the same fixed system message as training, greedy BF16 SDPA, batch size four, and a 192-token generation cap. The fixed message bypasses the date-dependent default in the Hub template. `Mistral3ForConditionalGeneration` loads the composite model, and only the language tower receives LoRA adapters. [Mistral model config](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16/blob/main/config.json) · [Model revision](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16/commit/fb3313d27dd71163eb24636a1845883489b542f2) · [Halo model support](../../agent-docs/models/ministral3.md)

`linkage_exact_match` requires every ID and typed field to match. `false_receipt_links` counts explicit receipt IDs for cases with no matching receipt, including otherwise malformed answers when the JSON can be parsed. `wrong_document_id_cases` counts cases with at least one explicit wrong ID. Malformed answers count as misses. The benchmark covers synthetic, single-line text records.

## Reproduce the three-seed validation

From a clean checkout in the Halo Hopper 1.3.0 image on one H100, set `LINKAGE_SCRATCH` to a new or empty writable directory and `LINKAGE_ADAPTER_DIR` to the local directory containing the measured `adapter_config.json` and `adapter_model.safetensors`. Run the [manifest evaluation command](../submission.yaml).

```bash
python competition/linkage/replay.py compare "$LINKAGE_SCRATCH" "$LINKAGE_ADAPTER_DIR"
```

The command regenerates and verifies the training file and the 96-case splits for seeds `73121`, `73127`, and `73139`. It verifies both adapter file hashes and loads each model once in its own process. Raw completions stay in scratch. The command prints strict scores by seed and pooled after both models finish.

The audited comparison was 0/288 to 274/288 strict exact, with zero malformed adapter answers and 10/96 false links on missing-receipt cases. The exploratory symmetric single-fence rescore was 68/288 to 274/288. It extracts one JSON block even when surrounded by prose and then keeps the same schema, values, and scorer. [Audit, hashes, and language counts](results/linkage64-multiseed-audited.json)

## Audit the archived comparison

From the checkout root, use the private evidence directory containing the original pilot, three-seed validation and both independent inference ZIPs, along with the two frozen independent JSONL folders. The CPU command verifies the archive, original checkpoint, source and corpus hashes and re-scores all preserved responses.

```bash
python -B competition/linkage/replay.py audit-archives "$NEW_SCRATCH" "$ARTIFACT_ROOT"
```

The report keeps the initial generated set, the three fresh seeds, and the two prompt conditions on the same 24 independent records separate. For receipt-present cases, it reports exact receipt ID and quantity, along with joint document exact match. For missing receipts, a correct null requires a well-formed answer. False links and malformed output remain separate counts. On the explicit-schema prompts, the archived adapter had 12/12 exact receipts and 12/12 valid null receipts with zero false links. Both sides had zero valid null receipts on the schema-omitted prompts.

For a future matched inference run, add `--independent-root "$ARTIFACT_ROOT"` to the existing `compare` command. The same model load per side serves all three generated seeds and both independent prompt conditions. The independent inputs and gold retain their original bytes. Both commands save `release-replay-report.json` in scratch.

Offline checks use the standard library and mocked inference.

```bash
python -B -m unittest discover -s competition/linkage -v
```
