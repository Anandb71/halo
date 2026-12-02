# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track `opt-inkling`
- Model `thinkingmachines/Inkling-2-Small`
- Category `data-processing`
- Reference row `inkling2-small-data-processing-cpu16`
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead @Anandb71
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

Halo encodes raw text in batches to reduce tokenizer call overhead. With a supported tokenizer and dataset format, it drops rejected rows during tokenization and avoids a separate filtering pass. The cache fingerprint covers the text layout and EOS settings used to create the packed dataset.

## Result

Paired timing against competition base `db5cca3f2f529557a50dc9c76d116469dfbbdb32` is pending.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-small-data-processing-cpu16
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Anandb71, 2026-12-02
