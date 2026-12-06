# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

Track `ft-mistral` using `mistralai/Ministral-3-8B-Instruct-2512-BF16`. Team lead @Anandb71.

- Branch of the public fork that holds the final code: [`ft-ministral`](https://github.com/Anandb71/halo/tree/ft-ministral)

[Release evidence and reproduction](linkage/RELEASE.md)

## What changed and why

<!-- Three to six sentences: what you changed, where in Halo, and why it is better. -->

The model links a target invoice to its order and receipt among same-supplier documents in English and French. It returns document IDs, integer quantities and prices in cents, with a null receipt when no matching document exists. The 64-step LoRA uses Halo's completion-only training. Generated evaluation uses layouts held out from training.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

On one RTX PRO 6000, joint exact match rose from **64/288 to 276/288** when both models received the same allowance for one JSON code fence. False receipt links fell from **24/96 to 9/96**. The strict score rose from **0/288 to 276/288** using the original H100-trained checkpoint. The base returned 288 malformed replies under the strict parser, and the adapter returned zero. The adapter scored 136/144 in English and 140/144 in French. [Audited RTX proof](linkage/results/linkage64-rtx-primary-audited.json)

| Fresh seed | Base | Adapter |
| --- | ---: | ---: |
| `73121` | 0/96 | 91/96 |
| `73127` | 0/96 | 91/96 |
| `73139` | 0/96 | 94/96 |

The historical H100 comparison scored 0/288 to 274/288 strict and 68/288 to 274/288 under the same fence rule. The rejected RTX hard-negative experiment tested a separate adapter. [H100 audit](linkage/results/linkage64-multiseed-audited.json) · [Hard-negative audit](linkage/results/linkage64-rtx-hard-negatives-audited.json)

## How to reproduce

Use the anonymous stock training command in the [manifest](submission.yaml) from either clean checkout. It verifies the pinned dataset, recipe and trainer bytes. A timed anonymous run is pending. To reproduce the recorded scores, run the manifest’s three-seed evaluation command once per arm on an RTX PRO 6000 with Halo Blackwell 1.3.0. Set `LINKAGE_ADAPTER_DIR` to the selected local adapter for the trained arm and leave it unset for the base. Use fresh writable `LINKAGE_SCRATCH` for each arm. Both arms save raw replies before scoring.

## Platforms used

AWS EC2 hosted the RTX evaluation without training updates. Modal hosted training of the selected checkpoint and the historical H100 evaluation. [RTX evidence](linkage/results/linkage64-rtx-primary-audited.json) · [H100 training proof](linkage/results/linkage64-cold-training.json)

## What it builds on

The recipe uses Halo SFT and the pinned Ministral checkpoint. [Ministral model revision](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16/commit/fb3313d27dd71163eb24636a1845883489b542f2)

## Limits

All records are synthetic single-line text. The three measured pairs share one checkpoint. Bare JSON compliance contributes to the strict gain, and false links remain an operational limitation.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Anandb71, 2026-12-02
