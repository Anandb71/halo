# Balanced raw-text tokenization for Nemotron

Team lead: @Anandb71

Track: `opt-nemotron`

Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`

Public fork branch: `codex/halo-opt-nemotron-balanced-tokenizer`

Stock CPU16 tokenization rose from 4,697,542.8 to 4,977,941.9 text tokens/s (+5.97%). The measured stage covers raw-text loading and CPU tokenization, ending before packing and training.

The raw-text map estimates row work from UTF-8 byte lengths using Arrow string offsets. It divides the source into contiguous worker shards and joins them in source order. The scalar tokenizer, rejection, and packing still use their existing code. Datasets retains its worker pool and cache handling.

Our Inkling entry batches tokenization and moves rejection into mapping. Gemma changes how mapping emits Arrow output. GPT-OSS vectorizes the separate rejection predicate. Nemotron changes how the native map assigns raw-text rows to workers.

Platforms used: Hugging Face Jobs

```sh
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-tokenization-cpu16
```

Use clean checkouts and separate empty caches. The paired command is `python scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-tokenization-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32`.
Release anchor `f97529981f64f407dd19a7665954d282cf6cf3e3` adds the standalone test footer to measured checkout `9ab42977458caaade2632a417eb2b0ffc3186a06`.

[Exact stock result](results/nemotron-balanced-cpu16/result.json) · [Stock report](results/nemotron-balanced-cpu16/report.log) · [Evidence](results/nemotron-balanced-cpu16/evidence.json)

## Acknowledgment

- Rules read and accepted by: @Anandb71, 2026-12-02
