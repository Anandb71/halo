# Faster Arrow output for Gemma data preparation

- Branch of the public fork that holds the final code: `codex/halo-opt-gemma-arrow-only`
Team lead: @Anandb71

The stock CPU16 row went from **3,195.8 to 3,589.6 rows/s** (+12.32%).
The cutoff for measured noise was 9.73%. All eight warm-up and timed launches matched 87 ordered
ID and sequence-length digest blocks across 22,159 packed rows and 90,458,604 tokens. The standalone command took 75.073s on the base and 73.362s on the candidate.

The preprocessed raw-text map still calls the stock Gemma tokenizer once per document. It creates an Arrow table with
32-bit token IDs and 8-bit masks, reuses token offsets for the masks, and passes rejection sentinels through the stock
filter before packing. The change lives in `halo/data/pipeline/text_rows.py` and `halo/data/preprocessed/tokenization.py`.

```sh
python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-data-processing-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
```

Run `measure` in clean checkouts of `db5cca3f2f529557a50dc9c76d116469dfbbdb32` and `9d79e2ce15bf50c9cc2c1fa81fe4955aba520b26` with separate empty scratch and Hub caches. Stock
preparation config: `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml`. The paired comparison uses 16 pinned CPUs on Hugging Face Jobs with CUDA hidden.
The RTX PRO 6000 only identifies the host. The measurement covers the pinned FineWeb-Edu sample and stock BFD packing.

[Exact stock result](results/gemma-arrow-only/result.json) · [Stock report](results/gemma-arrow-only/report.log) · [Evidence manifest](results/gemma-arrow-only/evidence.json)
