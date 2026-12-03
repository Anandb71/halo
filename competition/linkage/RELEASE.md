# Ministral linkage release evidence

Team lead @Anandb71 · Halo `ft-mistral`

## Measured candidate

The selected adapter comes from checkpoint 64 on `mistralai/Ministral-3-8B-Instruct-2512-BF16` at revision `fb3313d27dd71163eb24636a1845883489b542f2`. The run used one NVIDIA H100 with the Halo Hopper 1.3.0 image. It trained on 384 generated invoice, purchase-order, and receipt examples in English and French. The model returns typed document links, integer quantities, cents, and a null receipt for an absent match.

The staged adapter contains the two files below. Its license and notice ship with the model card.

| File | SHA-256 |
| --- | --- |
| `adapter_config.json` | `0e6b9c2ba1a5e1d4129d16a9b993e3133cf9908344fb6d946a13a59c789d9eb8` |
| `adapter_model.safetensors` | `4046f46d7fd84f399001310be5f3ce9c57869b8fec80acc5f4ef564419136ce7` |

The separate dataset contains all 384 training conversations under seed 42001 and four generated evaluation splits with separate inputs and gold. The H100 result in the manifest uses only seeds 73121, 73127, and 73139. Seed 73111 was the feasibility pilot. The dataset card and its `verification.json` identify every input and gold fingerprint.

## Paired H100 results

| Evaluation | Base | Adapter |
| --- | ---: | ---: |
| Three generated splits, strict typed match | 0/288 | 274/288 |
| Three generated splits, one-code-fence re-score | 68/288 | 274/288 |
| Independent 24-case holdout, explicit schema | 0/24 | 24/24 |
| Independent 24-case holdout, schema omitted | 0/24 | 0/24 |

The explicit-schema holdout includes twelve absent-receipt cases. The adapter returned a valid null on all twelve. On the generated splits it still made ten false links across 96 absent-receipt cases. The independent comparison is evidence for the given schema and checkpoint. [Generated H100 audit](results/linkage64-multiseed-audited.json) · [Independent H100 audit](results/linkage64-independent-audited.json)

## Replay the exact comparison

Use one H100 with Hopper 1.3.0. Download the staged adapter into `LINKAGE_ADAPTER_DIR`, and use empty writable `LINKAGE_SCRATCH`. The checkout validates both adapter file hashes and generates and verifies the three measured splits before prediction and scoring.

```bash
python competition/linkage/replay.py compare "$LINKAGE_SCRATCH" "$LINKAGE_ADAPTER_DIR"
```

The historical H100 cold replay measured the original generation and training commands. Its clock includes dataset generation, model load, the 64 updates, and the checkpoint save. [Cold training proof](results/linkage64-cold-training.json) · [Manifest](../submission.yaml)

## Retrain from a pinned public dataset revision

From an unchanged Halo checkout at `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`, use one RTX PRO 6000 in the stock Blackwell 1.3.0 image. Run the [stock retrain launcher](stock-train.sh) from the judging fork as shown below. Supply the published dataset repository ID and its exact 40-character commit.

```bash
bash /absolute/path/to/stock-train.sh "$LINKAGE_DATASET_REPO" "$LINKAGE_DATASET_REVISION"
```

The launcher anonymously downloads the original 384-row `data/train.jsonl` and `recipes/ministral-lora.yaml`, verifies their hashes and checks the stock trainer hash. It sets only the dataset and output paths to a new directory outside the checkout. The manifest embeds the stock command so the organizer base can run it. The RTX variant leaves the anonymous command timing unset until measured on both clean checkouts.

## Paired RTX evaluation

One AWS EC2 RTX PRO 6000 evaluated the pinned base and the original H100-trained adapter on the same 288 prompts. Strict exact was 0/288 and 276/288. The symmetric single-fence diagnostic gave 64/288 and 276/288, with 24/96 and 9/96 false receipt links. The base and adapter arms took 399.137 and 234.537 seconds, respectively. These times cover evaluation. [Audited RTX evidence](results/linkage64-rtx-primary-audited.json)

## RTX hard-negative follow-up

On an RTX PRO 6000, the original adapter and the candidate scored 276/288 and 242/288 strict joint exact on the frozen three-seed corpus. False receipt links went from 9/96 to 4/96. On the separate 96-case stress split, joint exact went from 79/96 to 74/96 and false receipt links from 16/48 to 5/48. The candidate missed the minimum 274/288 joint exact threshold. The original H100-trained adapter remains selected. [Audited matched RTX follow-up](results/linkage64-rtx-hard-negatives-audited.json)
