# Fixed-width activation checkpointing for Muse Glimmer

This private draft is for `opt-meta` in the `sft-step-time` category. The team lead is @Anandb71. The reference row is `muse-glimmer-30b-sft-lora-1gpu` for `meta-models/Muse-Glimmer-30B`.

## What changed

The change lets Halo choose a layer checkpointing interval when the preprocessed text has a verified fixed width. It uses the existing optimizer-step memory probe and preserves the stock collator and attention layout. Enable it with `HALO_SFT_FIXED_WIDTH_CHECKPOINTING=1`.

## Measurement status

The stock reference row uses the `train_sft` split of UltraChat. The complete matched GPU sweep and clean-checkout reproduction timing are pending. The manifest records the benchmark configuration and leaves the result fields empty.

## Acknowledgment

- Rules read and accepted by: @Anandb71, 2026-12-02
