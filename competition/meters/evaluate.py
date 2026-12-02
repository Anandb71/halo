"""Run matched greedy reconciliation with Nemotron Nano and an optional Halo adapter."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from meters import dump, parse_answer, read_index, reconcile, score, write_jsonl

MODEL = "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16"
REVISION = "dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f"
ASSISTANT = "<|im_start|>assistant\n<think></think>"
TURN_END = "<|im_end|>"
TARGETS = frozenset(("q_proj", "k_proj", "v_proj", "o_proj"))
MAX_LENGTH = 1024
MAX_NEW_TOKENS = 80


def validate_adapter(adapter):
    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    if config.get("base_model_name_or_path") != MODEL or config.get("revision") != REVISION:
        raise ValueError("Adapter does not record the pinned Nemotron Nano base and revision")
    if config.get("peft_type") != "LORA" or set(config.get("target_modules") or []) != TARGETS:
        raise ValueError("Expected Halo's attention-only LoRA adapter")
    if not (adapter / "adapter_model.safetensors").is_file():
        raise ValueError("Adapter checkpoint has no adapter_model.safetensors")


def generation_prompt(tokenizer, messages):
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if not text.endswith(ASSISTANT):
        raise ValueError("The generation prompt does not end in Nemotron's completion marker")
    return text


def verify_template(tokenizer, messages, answer, eos):
    from halo.data.chat_render import tokenize_rendered, tokenize_training_conversation  # noqa: PLC0415
    from halo.data.turn_markers import ends_with_terminator  # noqa: PLC0415

    prompt = generation_prompt(tokenizer, messages)
    completed = [*messages, {"role": "assistant", "content": answer}]
    rendered = tokenizer.apply_chat_template(completed, tokenize=False, add_generation_prompt=False)
    if rendered != prompt + answer + TURN_END + "\n":
        raise ValueError("Training does not render the exact inference prefix followed by the answer and turn stop")
    prefix = tokenize_rendered(tokenizer, prompt, for_generation=True, truncation=False, padding=False)["input_ids"]
    full = tokenize_training_conversation(tokenizer, completed, {}, eos, conversation_field="messages")["input_ids"]
    marker = tokenizer.encode(ASSISTANT, add_special_tokens=False)
    if not marker or prefix[-len(marker) :] != marker or full[: len(prefix)] != prefix or len(full) <= len(prefix):
        raise ValueError("Training and inference tokenization disagree at the completion boundary")
    if not ends_with_terminator(full, tokenizer, eos):
        raise ValueError("The completion has no recognized assistant turn terminator")
    return len(full), len(prefix)


def configure_tokenizer(tokenizer):
    tokenizer.pad_token = "<unk>"
    if tokenizer.pad_token_id != 0:
        raise ValueError("The pinned Nemotron pad token must map to ID 0")
    if tokenizer.eos_token != TURN_END or tokenizer.eos_token_id != 11:
        raise ValueError("The pinned Nemotron assistant turn end must map to ID 11")


def completion_stop_ids(tokenizer, config, generation):
    from halo.data.turn_markers import resolve_eos_token_ids  # noqa: PLC0415

    stops = resolve_eos_token_ids(tokenizer, config, generation)
    if generation.eos_token_id != 2 or stops != {2, 11}:
        raise ValueError(f"Unexpected pinned Nemotron turn endings {sorted(stops)}")
    return sorted(stops)


def preflight(directory):
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig, NemotronHConfig  # noqa: PLC0415

    config = AutoConfig.from_pretrained(MODEL, revision=REVISION, trust_remote_code=False)
    if not isinstance(config, NemotronHConfig) or config.architectures != ["NemotronHForCausalLM"]:
        raise ValueError("Expected the native Transformers NemotronHForCausalLM checkpoint")
    layer_types = Counter(config.layer_types)
    if layer_types != {"linear_attention": 21, "mlp": 17, "full_attention": 4}:
        raise ValueError(f"Unexpected pinned dense Nemotron Nano layer types {dict(layer_types)}")
    generation = GenerationConfig.from_pretrained(MODEL, revision=REVISION)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, trust_remote_code=False)
    configure_tokenizer(tokenizer)
    eos = completion_stop_ids(tokenizer, config, generation)

    train_max = 0
    for row in read_index(directory / "train.jsonl").values():
        messages = row["messages"]
        if [message["role"] for message in messages] != ["system", "user", "assistant"]:
            raise ValueError(f"Unexpected training roles in {row['id']}")
        answer = messages[-1]["content"]
        if parse_answer(answer) is None:
            raise ValueError(f"Malformed target in {row['id']}")
        length, prefix_length = verify_template(tokenizer, messages[:-1], answer, eos)
        if length - prefix_length > MAX_NEW_TOKENS:
            raise ValueError(f"Training target {row['id']} exceeds the evaluation generation budget")
        train_max = max(train_max, length)
    eval_max = 0
    for row in read_index(directory / "eval_inputs.jsonl").values():
        if [message["role"] for message in row["messages"]] != ["system", "user"]:
            raise ValueError(f"Unexpected evaluation roles in {row['id']}")
        answer = dump(reconcile(row["case"]))
        length, prefix_length = verify_template(tokenizer, row["messages"], answer, eos)
        if length - prefix_length > MAX_NEW_TOKENS:
            raise ValueError(f"Evaluation target {row['id']} exceeds the generation budget")
        eval_max = max(eval_max, prefix_length + MAX_NEW_TOKENS)
    if max(train_max, eval_max) > MAX_LENGTH:
        raise ValueError(f"Train/eval maximum length {train_max}/{eval_max} exceeds {MAX_LENGTH}")
    return {
        "model": MODEL,
        "revision": REVISION,
        "native_config": type(config).__name__,
        "layer_types": dict(layer_types),
        "eos_token_ids": eos,
        "max_train_tokens": train_max,
        "max_eval_budget": eval_max,
    }


def load_generator(adapter):
    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import GenerationConfig  # noqa: PLC0415

    from halo.data.chat_render import tokenize_rendered  # noqa: PLC0415
    from halo.distributed.parallelism_config import ParallelismConfig  # noqa: PLC0415
    from halo.model_loading.parallel.loader import load_distributed_model  # noqa: PLC0415

    if torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one CUDA GPU for batch-one evaluation")
    if adapter is not None:
        validate_adapter(adapter)
    model, tokenizer = load_distributed_model(
        MODEL,
        ParallelismConfig(ep_size=1, use_grouped_gemm=False),
        dtype=torch.bfloat16,
        revision=REVISION,
        trust_remote_code=False,
        attn_implementation="sdpa",
        use_liger_kernel=False,
        check_tokenizer=configure_tokenizer,
    )
    stops = completion_stop_ids(tokenizer, model.config, model.generation_config)
    decoding = GenerationConfig(
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        num_beams=1,
        use_cache=True,
        eos_token_id=stops,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=model.generation_config.bos_token_id,
    )
    if adapter is not None:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False, local_files_only=True)
    model.eval()

    @torch.inference_mode()
    def complete(messages):
        prompt = generation_prompt(tokenizer, messages)
        inputs = tokenize_rendered(
            tokenizer, prompt, for_generation=True, return_tensors="pt", truncation=False, padding=False
        ).to("cuda:0")
        prompt_length = inputs["input_ids"].shape[1]
        if prompt_length + MAX_NEW_TOKENS > MAX_LENGTH:
            raise ValueError("Generation would exceed the training context budget")
        ids = model.generate(**inputs, generation_config=decoding)[0, prompt_length:].tolist()
        if ids and ids[-1] in stops:
            ids.pop()
        return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    return complete


def evaluate(directory, output, make_generator):
    inputs = read_index(directory / "eval_inputs.jsonl")
    if output.exists():
        raise FileExistsError(f"Prediction file already exists: {output}")
    complete = make_generator()
    predictions = {case_id: {"id": case_id, "response": complete(row["messages"])} for case_id, row in inputs.items()}
    write_jsonl(output, predictions.values())
    return score(inputs, read_index(directory / "eval_gold.jsonl"), predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("predictions", type=Path, nargs="?")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    try:
        if args.preflight:
            if args.adapter is not None or args.predictions is not None:
                parser.error("--preflight needs only the corpus directory")
            result = preflight(args.directory)
        else:
            if args.predictions is None:
                parser.error("Provide an output path for raw predictions")
            result = evaluate(args.directory, args.predictions, lambda: load_generator(args.adapter))
        sys.stdout.write(dump(result) + "\n")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
