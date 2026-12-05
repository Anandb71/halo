# Fixed-width activation checkpointing for Muse Glimmer

This entry is for `opt-meta` in the `sft-step-time` category.

Team lead: @Anandb71

Final branch: [`codex/halo-opt-meta-glimmer-h200`](https://github.com/Anandb71/halo/tree/codex/halo-opt-meta-glimmer-h200).

The reference row is `muse-glimmer-30b-sft-lora-1gpu` for `meta-models/Muse-Glimmer-30B`.

## What changed

The change lets Halo choose a layer checkpointing interval when the preprocessed text has a verified fixed width. It uses the existing optimizer-step memory probe and preserves the stock collator and attention layout. Enable it with `HALO_SFT_FIXED_WIDTH_CHECKPOINTING=1`.

## Results

The stock result block reports **2360.8 → 2614.0 tokens/s/GPU** on one H200. Its aggregate gain was **1.1073×**. The grid used three interleaved repeats per side at each physical point and retained all twelve stock labels, including aliases and out-of-memory outcomes. [Unchanged stock result](results/glimmer-h200-v6/result.json)

| Stock point | Outcome |
| --- | --- |
| seq 1k, batch 1 | compared |
| seq 1k, largest batch that fits (16) | compared |
| seq 2k, batch 1 | compared |
| seq 2k, largest batch that fits (8) | compared |
| seq 4k, batch 1 | compared |
| seq 4k, largest batch that fits (5) | compared |
| seq 8k, batch 1 | compared |
| seq 8k, largest batch that fits (2) | compared |
| seq 16k, batch 1 | compared |
| seq 16k, largest batch that fits (1) | compared |
| seq 32k, batch 1 | common oom |
| seq 32k, largest batch that fits (1) | common oom |

## Reproduce

Run `run.command` in the manifest from each clean checkout in the stock Halo Hopper image. It measures `4096x1` with fresh scratch and caches. The candidate command took **154.753 seconds** from cold scratch, including the model download and data preparation. The stock trainer timer and the full-grid rates measure different intervals. [Cold replay proof](results/glimmer-h200-v6/cold-reproduction.json)

## Platforms used

Hugging Face Jobs supplied one H200 for the stock grid and the separate cold reproduction. Hugging Face Hub supplied the pinned public Glimmer weights and UltraChat training split. Trainer packing was disabled.

## Acknowledgment

- Rules read and accepted by: @Anandb71, 2026-12-02
