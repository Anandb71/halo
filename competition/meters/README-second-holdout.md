# Second Nano evidence holdout

This validation reuses the sealed checkpoint from the first RTX 3050 NF4 run. It keeps the exact system instruction, training bytes, scorer, six scenario counts, and paired contrast counts. The second 96-case split has fresh meter facts, new case and source identifiers, and three new renderings of the same ledger fields. The generator verifies that its normalized facts and groups do not overlap the earlier training or evaluation splits.

From this checkout in WSL, use the existing pinned local runtime and a fresh output directory.

~~~bash
runtime=../halo-aws/artifacts/wsl-runtime
"$runtime/venv/bin/python" -B competition/meters/validate_nf4_holdout.py \
  "$runtime/runs/nano4b-nf4-evidence-A3juhtVE" "$runtime/runs/nano4b-second-holdout" \
  "$runtime/nano4b-qlora-smoke.py"
~~~

The command uses the existing cached model and separately loads base and adapter in batch-one native NF4 storage with BF16 compute. Each load must match the quantization signature sealed in the first run. The run performs zero training updates. It keeps the raw responses and the existing model-only, paired, and canonical reconciliation scores alongside the checkpoint and SHA-256 proof. The total deadline is 25 minutes.

The second split uses seed `176813`. Its input SHA-256 is `9f11210d0d6bc30a57038de5d636a321c53448e47bef39fcee5496369adca36a`, gold SHA-256 is `4032438184f4fa7b28b9065582f8592d6e142640043be55594a35ed589441b10`, and split manifest SHA-256 is `75b83a25b57e8eca7d3d67c67fc6863dce33d8bd25b1d9c3ac74116d5a35aced`. The first run remains the source of the adapter and training data. The second split is a local development measurement.

## Third split and the three-seed report

The third split uses seed `190081`, new dates, independently drawn ledger facts, and a disjoint namespace. It reuses the second split's three formats and case mix. The input SHA-256 is `4c4c25efc96c3744613122abf226893ad4cf0b015076108a2d6f955e64268147`, gold SHA-256 is `6d107c40b472037e616194a898ef3160146f0781a5b2cd9b09e5488cf9ca874a`, and split manifest SHA-256 is `d2a0d00352308148e6987532b61af4526cc9dc67168891c53a0bb16e4bdb93ad`. The same training data and adapter remain sealed.

~~~bash
runtime=../halo-aws/artifacts/wsl-runtime
"$runtime/venv/bin/python" -B competition/meters/validate_nf4_holdout.py \
  "$runtime/runs/nano4b-nf4-evidence-A3juhtVE" "$runtime/runs/nano4b-third-holdout" \
  "$runtime/nano4b-qlora-smoke.py" --seed 190081
~~~

After all evaluations finish, pass the three completed directories in seed order. The report checks the data and adapter hashes and matched NF4 signatures, then rescores the raw responses. It prints counts per seed and a 288-case aggregate for each side.

~~~bash
python -B competition/meters/report_nf4_holdouts.py FIRST_RUN SECOND_RUN THIRD_RUN
~~~

This report covers three local evaluation seeds for one saved checkpoint. Independent training runs and eligible-hardware measurements remain separate.
