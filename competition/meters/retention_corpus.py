"""Recreate the exact Nano retention curriculum and its three development splits."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import mixed_training as mixed
import scope_training as scope
from curriculum import fingerprints
from meters import read_index
from replay_bf16 import PREFLIGHT as BASE_PREFLIGHT
from replay_bf16 import freeze_corpus, load

SOURCE_COMMIT = "bf2649af9bc1673e1cd5ae8efbf068b58ad6045a"
SOURCE = {
    "competition/meters/mixed_training.py": "350c00d4f2bfceb440506664a66853c82369d33cc25f257677bfd24dff2a7a55",
    "competition/meters/scope_training.py": "4371203427bcb8341b279586e460767c0e53dfb75d9ad97778e9a989a2e11c8c",
    "competition/meters/holdout_fourth.py": "f92af700d576c0292c64643a96398d5228a804a64ab7e017a58b95759033e6fd",
    "competition/meters/eval_bf16_holdouts.py": "974611e3d0a97528f406f7400b96c7c077b3f339da0706ea8384ed272e3cb851",
    "competition/meters/report_nf4_holdouts.py": "69503a57c209b0770f60bf27a342ea12865de4fd54edeb01b00ddb3bab4b67a3",
    "competition/meters/validate_nf4_holdout.py": "e233b9d910938ed628f9863daf3c094d0e7b1aa63c7305272867edccfffb8c0e",
}
CORPUS = {
    "train.jsonl": "91e9a2f4eaa6f632327a2a60858daaac23bd7c05be13b7c200630d18b6f6b17f",
    "eval_inputs.jsonl": "ddaacc3603386af35538b5fa1773928369119a2379fcd6a4941e2b90c0b416b3",
    "eval_gold.jsonl": "18c336b3ce269756a53bbe48b82bab3721b8a19da797af2c288ae0358a2fe7e4",
    "manifest.json": "ec49183b0de0dc53a3b908817ebfc264a220a28888a8e74d0f9b35fffcae5d04",
    "mixed-training.json": "d4f33ea61238df23a542d4dde20b8a4c488c0a9931ea5e8675352b1b312f00e7",
}
PREFLIGHT = BASE_PREFLIGHT | {"max_train_tokens": 406, "max_eval_budget": 368}
STEPS = 120


def generate(directory):
    directory.mkdir(parents=True, exist_ok=True)
    if any((directory / name).exists() or (directory / name).is_symlink() for name in (*CORPUS, "sealed")):
        raise FileExistsError("Use a new retention corpus directory")
    with TemporaryDirectory(prefix="halo-retention-", dir=directory) as scratch:
        generated = Path(scratch)
        proof = mixed.generate(generated)
        if proof["train_rows"] != 480 or proof["optimizer_steps"] != STEPS:
            raise ValueError("Expected the frozen 480-row, 120-update curriculum")
        for name in ("train.jsonl", "mixed-training.json"):
            shutil.move(generated / name, directory / name)

    sealed = directory / "sealed"
    scope.freeze_eval(sealed)
    splits = [sealed / str(seed) for seed in scope.SEEDS]
    for name in ("eval_inputs.jsonl", "eval_gold.jsonl"):
        (directory / name).write_bytes(b"".join((split / name).read_bytes() for split in splits))
        if len(read_index(directory / name)) != 288:
            raise ValueError("Expected 288 cases across the three frozen development splits")
    pairs = {}
    for split in splits:
        split_pairs = load(split / "manifest.json")["eval_pairs"]
        if pairs.keys() & split_pairs.keys():
            raise ValueError("Sealed development families overlap")
        pairs.update(split_pairs)
    scope.write_json(directory / "manifest.json", {
        "seeds": {"train": mixed.SEED, "eval": list(scope.SEEDS)},
        "counts": {"train": proof["train_rows"], "eval": 288},
        "file_sha256": fingerprints(directory),
        "eval_pairs": pairs,
    })
    freeze_corpus(directory, CORPUS)
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        generate(args.directory)
    except (OSError, ValueError) as error:
        parser.error(str(error))
