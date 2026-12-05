# Faster Arrow rejection filtering for GPT-OSS

Team lead: @Anandb71

Track: `opt-gpt-oss`

Model: `openai/gpt-oss-20b`

Public fork branch: `codex/halo-opt-gpt-oss-arrow-rejection`

Stock throughput rose from 4,270.8 to 5,017.1 rows/s
(+17.47%). The benchmark ends at CPU data preparation, before any training steps or GPU work.

Post-tokenization rejection uses Arrow list lengths, mask offsets, and a vectorized reduction over numeric mask values. This preserves the ordered retained rows and their original tokens and masks. The stock tokenizer and BFD packer are unchanged. The normal text preprocessing path still uses the coordinated filter and its cache.

Our Gemma entry changes how the mapping step emits Arrow data. Our Inkling entry batches tokenization and rejects rows during mapping. This GPT-OSS entry keeps the stock standalone filter stage and accelerates its rejection predicate. Its source tree contains neither earlier patch.

Platforms used: Hugging Face Jobs

```sh
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-data-processing-cpu16
```

Use clean checkouts with separate empty scratch and Hub caches. The paired command is
`python scripts/benchmarks/reference/compare.py run gpt-oss-20b-data-processing-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32`. The release code at `0593db7895a47d76a507ab443346fcfe7d7c6da7` has the same tree as measured code
`df27e1dbff2a475d1703ad5741bce24f365285f3`. The stock workload uses FineWeb-Edu `sample-10BT` and 16 pinned CPUs with CUDA hidden.

[Exact stock result](results/gptoss-arrow-rejection/result.json) · [Stock report](results/gptoss-arrow-rejection/report.log) · [Evidence](results/gptoss-arrow-rejection/evidence.json)

## Acknowledgment

- Rules read and accepted by: @Anandb71, 2026-12-02
