# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track `opt-inkling`
- Model `thinkingmachines/Inkling-2-Small`
- Category `data-processing`
- Reference row `inkling2-small-data-processing-cpu16`
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @Anandb71
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

Halo encodes raw text in batches to reduce tokenizer call overhead. With a supported tokenizer and dataset format, it drops rejected rows during tokenization and avoids a separate filtering pass. The cache fingerprint covers the text layout and EOS settings used to create the packed dataset.

## Result

The stock CPU16 benchmark rose from **2,981.4 to 4,198.0 rows/s (+40.80%)** against `db5cca3f2f529557a50dc9c76d116469dfbbdb32`. Both arms produced identical ordered output digests. Median launch-to-exit time fell from 45.3 to 35.6 seconds. The standalone cold base and candidate commands reproduced the same digest. [Stock result](results/inkling-cpu16-rtx6000/result.json), [cold command evidence](results/inkling-cpu16-rtx6000/handoff.json)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-small-data-processing-cpu16
```

Use fresh scratch and Hub caches on a GPU host with 16 available CPUs. The benchmark ran on the CPUs of one AWS `g7e.4xlarge` with an RTX PRO 6000 Blackwell. The manifest reserves 1.02 minutes for the candidate's cold command.

## What it builds on

The measurement uses Halo's stock FineWeb-Edu reference row and the pinned Inkling 2 Small tokenizer specified by that row.

## Limits

The measured workload is packed raw-text dataset preparation for the pinned tokenizer on one CPU16 host. The results describe dataset preprocessing throughput.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Anandb71, 2026-12-02
