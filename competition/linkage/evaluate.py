"""Run pinned Ministral linkage inference and score saved raw completions."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

from generate import write_jsonl
from score import evaluation_prompts, read_index, score

RECIPE = Path(__file__).with_name("ministral-lora.yaml")
MAX_NEW_TOKENS = 192


def validate_adapter(adapter, model_id, revision):
    if not adapter.is_dir():
        raise ValueError(f"Adapter must be a local checkpoint directory: {adapter}")
    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    if (
        not isinstance(config, dict)
        or config.get("peft_type") != "LORA"
        or config.get("base_model_name_or_path") != model_id
    ):
        raise ValueError(f"Adapter must be LoRA weights for {model_id}")
    if config.get("revision") != revision:
        raise ValueError(f"Adapter must target the pinned base revision {revision}")


def generate_batch(prompts, tokenizer, model, decoding, device):
    encoding = tokenizer.apply_chat_template(
        prompts, tokenize=True, add_generation_prompt=True, padding=True, return_dict=True, return_tensors="pt"
    ).to(device)
    token_ids = model.generate(**encoding, generation_config=decoding)
    continuation = token_ids[:, encoding["input_ids"].shape[1] :]
    return tokenizer.batch_decode(continuation, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def load_generator(adapter, device):
    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from ruamel.yaml import YAML  # noqa: PLC0415
    from transformers import AutoTokenizer, GenerationConfig, Mistral3ForConditionalGeneration  # noqa: PLC0415

    recipe = YAML(typ="safe").load(RECIPE)
    model_id, revision = recipe["model_name_or_path"], recipe["model_revision"]
    if adapter is not None:
        validate_adapter(adapter, model_id, revision)
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Run inference in a Halo GPU container or pass --device cpu.")
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = Mistral3ForConditionalGeneration.from_pretrained(
        model_id,
        revision=revision,
        dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        attn_implementation="sdpa",
        device_map={"": device},
    )
    decoding = GenerationConfig(
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        num_beams=1,
        num_return_sequences=1,
        return_dict_in_generate=False,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=model.generation_config.bos_token_id,
    )
    if adapter is not None:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False, local_files_only=True)
    model.eval()

    @torch.inference_mode()
    def complete(prompts):
        return generate_batch(prompts, tokenizer, model, decoding, device)

    return complete


def predict(dataset_dir, output, make_generator, batch_size):
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    if output.resolve() in {
        (dataset_dir / name).resolve() for name in ("train.jsonl", "eval_inputs.jsonl", "eval_gold.jsonl")
    }:
        raise ValueError("Write predictions to a separate file from the corpus")
    inputs = read_index(dataset_dir / "eval_inputs.jsonl")
    prompts = list(evaluation_prompts(inputs).items())
    complete = make_generator()
    predictions = {}
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        answers = complete([prompt for _, prompt in batch])
        if len(answers) != len(batch) or any(not isinstance(answer, str) for answer in answers):
            raise ValueError("Generation must return one raw string per input")
        for (key, _), answer in zip(batch, answers, strict=True):
            predictions[key] = {"id": key, "answer": answer}

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as stage:
        temporary = Path(stage) / "predictions.jsonl"
        write_jsonl(temporary, predictions.values())
        temporary.replace(output)
    return inputs, predictions


def evaluate(dataset_dir, output, make_generator, batch_size):
    inputs, predictions = predict(dataset_dir, output, make_generator, batch_size)
    return score(
        read_index(dataset_dir / "train.jsonl"), inputs, read_index(dataset_dir / "eval_gold.jsonl"), predictions
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--predictions-only", action="store_true")
    args = parser.parse_args()

    def make_generator():
        return load_generator(args.adapter, args.device)

    try:
        if args.predictions_only:
            _, predictions = predict(args.directory, args.predictions, make_generator, args.batch_size)
            result = {"cases": len(predictions)}
        else:
            result = evaluate(args.directory, args.predictions, make_generator, args.batch_size)
    except ImportError as error:
        parser.error(f"Run inference inside the Halo 1.3.0 image: {error}")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    sys.stdout.write(json.dumps(result, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
