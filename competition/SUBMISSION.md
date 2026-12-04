# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track `opt-inkling`
- Model `thinkingmachines/Inkling-2-Small`
- Category `data-processing`
- Reference row `inkling2-small-data-processing-cpu16`
- Team lead @Anandb71
- Private review for the [opt-inkling-cpu16](https://github.com/Anandb71/halo/tree/opt-inkling-cpu16) submission branch

## What changed and why

Halo encodes raw text in batches to reduce tokenizer call overhead. With a supported tokenizer and dataset format, it drops rejected rows during tokenization. On the fused path into the packer, it also skips allocating and writing the intermediate all-ones attention masks that packing discards. Unpacked and fallback paths retain their existing mask behavior.

## Result

The stock CPU16 benchmark rose from **2,989.4 to 4,420.3 rows/s (+47.86%)** against `db5cca3f2f529557a50dc9c76d116469dfbbdb32`. All measured runs produced identical ordered output digests. Median paired launch-to-exit time fell from 45.3 to 34.5 seconds. The archived stock cold command took 73.137 seconds, and the fresh candidate cold command took 56.354 seconds. Both used the original host class and reproduced the paired output digest. [Stock result](results/inkling-cpu16-packed-mask/result.json) · [Cold command evidence](results/inkling-cpu16-packed-mask/handoff.json)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-small-data-processing-cpu16
```

Use fresh scratch and Hub caches on a host with at least 16 available CPUs. The benchmark ran on 16 pinned CPUs of an AWS `g7e.4xlarge`. The manifest records 0.94 minutes for the candidate's cold command.

## What it builds on

The measurement uses Halo's stock FineWeb-Edu reference row and the pinned Inkling 2 Small tokenizer specified by that row.

## Limits

The measured workload is packed raw-text dataset preparation for the pinned tokenizer on one CPU16 host. The results describe dataset preprocessing throughput.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Anandb71, 2026-12-02
