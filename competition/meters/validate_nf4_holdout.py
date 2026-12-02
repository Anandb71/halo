"""Validate the sealed local NF4 Nano adapter on a frozen additional evidence split."""

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import evidence_mask as evidence
from curriculum import audit_isolation, conflict_pair, fingerprints, unit_equivalent, window_pair
from meters import _case, reconcile, write_jsonl
from replay_bf16 import CORPUS, MODEL, REPO, REVISION, SOURCE_COMMIT, load, sha, verify_source

HOLDOUT_SEED, HOLDOUT_OFFSET = 176813, 910000
HOLDOUT_MONTH = "2033-08"
THIRD_SEED = 190081
HOLDOUT_PARAMETERS = {HOLDOUT_SEED: (HOLDOUT_OFFSET, HOLDOUT_MONTH), THIRD_SEED: (960000, "2034-11")}
CASE_COUNT = 96
DEADLINE_SECONDS = 25 * 60
CHECKPOINT = Path("checkpoints/checkpoint-96")
HELPER_SHA = "55e25e06bc401eb224c6ea33fe3ebffd3db7127069572a5740766909a1c77a15"
ADAPTER = {
    "adapter_config.json": "6e423760723a777f0e3901640ecb48b60d0a3cc64566b6914fc101930a76a176",
    "adapter_model.safetensors": "e8257d2ea6765e166e77ae32f773c05e12f2d802f9e07743257c8e795d4bc2fb",
}
ORIGINAL_PROOF = {
    "source.json": "f0c6549324a84966d9930dca168def85ce1dfeb26d5e5a9110eba740f7b022f2",
    "training-proof.json": "528378d9ccb7d107816463b0562d5529e7543bb55094b4002ae6df6e749e0cca",
    "base-nf4.json": "3d4392fb43516defbd079279ab02397984e301e85f6b37babf4c7575519db602",
    "adapter-nf4.json": "3d4392fb43516defbd079279ab02397984e301e85f6b37babf4c7575519db602",
}
HOLDOUT = CORPUS | {
    "eval_inputs.jsonl": "9f11210d0d6bc30a57038de5d636a321c53448e47bef39fcee5496369adca36a",
    "eval_gold.jsonl": "4032438184f4fa7b28b9065582f8592d6e142640043be55594a35ed589441b10",
    "manifest.json": "75b83a25b57e8eca7d3d67c67fc6863dce33d8bd25b1d9c3ac74116d5a35aced",
}
THIRD_HOLDOUT = CORPUS | {
    "eval_inputs.jsonl": "4c4c25efc96c3744613122abf226893ad4cf0b015076108a2d6f955e64268147",
    "eval_gold.jsonl": "6d107c40b472037e616194a898ef3160146f0781a5b2cd9b09e5488cf9ca874a",
    "manifest.json": "d2a0d00352308148e6987532b61af4526cc9dc67168891c53a0bb16e4bdb93ad",
}
HOLDOUTS = {HOLDOUT_SEED: HOLDOUT, THIRD_SEED: THIRD_HOLDOUT}
PROOF_FILES = {HOLDOUT_SEED: "second-holdout-proof.json", THIRD_SEED: "third-holdout-proof.json"}
LAYOUTS = (
    (
        "Meter {meter}, report from {start} through {end}.",
        "UTC={utc} | reading={value} {unit} | meter={meter} | ID={source_id}",
    ),
    ("Period {start} to {end} for meter {meter}.", "Log {source_id} from {meter}: {value} {unit} @ {utc}"),
    ("Request {meter} in [{start}, {end}].", "{source_id}; {value} {unit}; UTC {utc}; device {meter}"),
)


def build_holdout(seed=HOLDOUT_SEED):
    offset, month = HOLDOUT_PARAMETERS[seed]
    seen_eval = evidence.build_split("eval")
    design = {
        row["group"]: (row["kind"], evidence.PAIRED_CONTRASTS.get(row["kind"], row["scenario"])) for row in seen_eval
    }
    variants = {"duplicate_conflict": conflict_pair, "window_scope": window_pair, "meter_scope": evidence.meter_pair}
    rng = random.Random(seed)
    heldout = []
    for index, (_, (kind, scenario)) in enumerate(sorted(design.items())):
        number = offset + index
        case = _case(rng, number, scenario, "eval")
        for field in ("start", "end"):
            case[field] = month + case[field][7:]
        for row in case["readings"]:
            row["utc"] = month + row["utc"][7:]
        if kind == "unit_equivalence":
            arms = [(scenario, case), (scenario, unit_equivalent(case, rng))]
        else:
            arms = variants[kind](case) if kind in variants else [(scenario, case)]
        rng.shuffle(arms)
        for label, arm in arms:
            heldout.append(
                {
                    "id": f"C{offset + len(heldout):06d}",
                    "group": f"G{number:06d}",
                    "kind": kind,
                    "scenario": label,
                    "case": arm,
                    "layout": index % len(LAYOUTS),
                }
            )
    rng.shuffle(heldout)
    prior = evidence.build_split("train") + seen_eval
    if seed == THIRD_SEED:
        prior += build_holdout()
    audit_isolation(prior, heldout)
    return heldout


def messages(case, layout):
    request, record = LAYOUTS[layout]
    rows = "\n".join(record.format(**row) for row in case["readings"])
    return [
        {"role": "system", "content": evidence.SYSTEM},
        {"role": "user", "content": request.format(**case) + "\n" + rows},
    ]


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def generate(directory, original_train, seed=HOLDOUT_SEED):
    if sha(original_train) != CORPUS["train.jsonl"]:
        raise ValueError("Expected the exact original 384 training rows")
    rows = build_holdout(seed)
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError("Holdout directory must be empty")
    shutil.copyfile(original_train, directory / "train.jsonl")
    write_jsonl(
        directory / "eval_inputs.jsonl",
        ({"id": row["id"], "messages": messages(row["case"], row["layout"]), "case": row["case"]} for row in rows),
    )
    write_jsonl(
        directory / "eval_gold.jsonl",
        (
            {
                "id": row["id"],
                "scenario": row["scenario"],
                "mask": evidence.make_mask(row["case"]),
                "answer": reconcile(row["case"]),
            }
            for row in rows
        ),
    )
    pairs = {}
    for row in rows:
        if row["kind"] != "ordinary":
            pair = pairs.setdefault(row["group"], {"kind": row["kind"], "members": []})
            pair["members"].append(row["id"])
    write_json(
        directory / "manifest.json",
        {
            "seeds": {"train": evidence.TRAIN_SEED, "eval": seed},
            "file_sha256": fingerprints(directory),
            "counts": {"train": 384, "eval": len(rows)},
            "eval_pairs": pairs,
        },
    )


def checked_files(directory, checksums):
    for name, expected in checksums.items():
        path = directory / name
        if path.is_symlink() or sha(path) != expected:
            raise ValueError(f"Sealed file differs: {path}")


def run(original, scratch, helper, seed=HOLDOUT_SEED):
    started = time.monotonic()
    frozen = HOLDOUTS[seed]
    inherited = verify_source()
    original, scratch, helper = original.resolve(), scratch.resolve(), helper.resolve()
    if scratch.is_relative_to(original) or scratch.is_relative_to(REPO):
        raise ValueError("Use fresh scratch outside the original run and source checkout")
    checked_files(original, CORPUS | ORIGINAL_PROOF)
    checked_files(original / CHECKPOINT, ADAPTER)
    if sha(helper) != HELPER_SHA:
        raise ValueError("Expected the exact validated local NF4 inference helper")
    generate(scratch, original / "train.jsonl", seed)
    checked_files(scratch, frozen)
    safe_helper = scratch / "nf4-inference.py"
    shutil.copyfile(helper, safe_helper)
    checked_files(scratch, {safe_helper.name: HELPER_SHA})
    checkpoint = scratch / CHECKPOINT
    checkpoint.mkdir(parents=True)
    for name in ADAPTER:
        shutil.copyfile(original / CHECKPOINT / name, checkpoint / name)
    checked_files(checkpoint, ADAPTER)
    plan = load(original / "source.json")
    plan["dataset_sha256"] = fingerprints(scratch)
    write_json(scratch / "source.json", plan)
    signature = load(original / "base-nf4.json")
    env = os.environ | {
        "PYTHONPATH": str(REPO),
        "HF_HOME": str(helper.parent / "huggingface"),
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "WANDB_MODE": "disabled",
        "TOKENIZERS_PARALLELISM": "false",
    }
    phases = {"preflight": "preflight.json", "base": "base-metrics.json", "adapter": "adapter-metrics.json"}
    timings = {}
    for phase, output in phases.items():
        stage_start = time.monotonic()
        remaining = DEADLINE_SECONDS - (stage_start - started)
        if remaining <= 0:
            raise TimeoutError("Holdout exceeded 25 minutes")
        command = [sys.executable, "-B", str(safe_helper), str(REPO), str(scratch), phase]
        with (scratch / output).open("xb") as stdout, (scratch / f"{phase}.log").open("xb") as stderr:
            subprocess.run(command, cwd=REPO, env=env, stdout=stdout, stderr=stderr, timeout=remaining, check=True)
        timings[phase] = round(time.monotonic() - stage_start, 3)
        result = load(scratch / output)
        if phase == "preflight":
            if (
                result["model"] != MODEL
                or result["revision"] != REVISION
                or result["max_train_tokens"] != 345
                or not 0 < result["max_eval_budget"] <= evidence.MAX_LENGTH
                or result["eos_token_ids"] != [2, 11]
            ):
                raise ValueError("Holdout did not match the pinned tokenizer and context")
        elif load(scratch / f"{phase}-nf4.json") != signature or result["model_only"]["cases"] != CASE_COUNT:
            raise ValueError(f"Phase {phase} differs from the sealed NF4 or full-case proof")
    checked_files(scratch, frozen)
    checked_files(checkpoint, ADAPTER)
    checked_files(original / CHECKPOINT, ADAPTER)
    if time.monotonic() - started >= DEADLINE_SECONDS:
        raise TimeoutError("Holdout exceeded 25 minutes")
    raw_files = ("base.jsonl", "adapter.jsonl", "base-nf4.json", "adapter-nf4.json", *phases.values())
    proof = {
        "source_commit": SOURCE_COMMIT,
        "source_file_sha256": inherited,
        "validation_runner_sha256": sha(Path(__file__)),
        "original_run_proof_sha256": ORIGINAL_PROOF,
        "checkpoint_sha256": ADAPTER,
        "helper_sha256": HELPER_SHA,
        "corpus_sha256": frozen,
        "output_sha256": {name: sha(scratch / name) for name in raw_files},
        "eval_rows": CASE_COUNT,
        "training_updates": 0,
        "stage_seconds": timings,
    }
    write_json(scratch / PROOF_FILES[seed], proof)
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original_run", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("nf4_helper", type=Path)
    parser.add_argument("--seed", type=int, choices=tuple(HOLDOUTS), default=HOLDOUT_SEED)
    args = parser.parse_args()
    try:
        proof = run(args.original_run, args.scratch, args.nf4_helper, args.seed)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{error}\n")
    sys.stdout.write(json.dumps(proof, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
