"""Smoke-test the pinned non-thinking Qwen3 pair with the published DFlash backend."""

import hashlib
import importlib.metadata
from pathlib import Path

from huggingface_hub import hf_hub_download
import torch

from measure import device_memory
from prepare import LOCAL, ROOT, read_json, write_json


def main():
    from dflash.benchmark import apply_chat_template, load_transformers_models, stop_token_ids
    from dflash.model import dflash_generate

    models = read_json(ROOT / "models.json")
    paths = []
    for name in ("fallback_target", "fallback_draft"):
        model = models[name]
        config = Path(hf_hub_download(model["repo"], "config.json", revision=model["revision"], local_files_only=True))
        paths.append(str(config.parent))

    rows = read_json(LOCAL / "dapo-questions.json")[:3]
    records = []
    cap = 128
    with device_memory() as memory:
        device = torch.device("cuda:0")
        target, drafter, tokenizer = load_transformers_models(*paths, device)
        for row in rows:
            messages = [{"role": "user", "content": row["problem"] + "\n\nPut the final answer in \\boxed{}."}]
            text = apply_chat_template(tokenizer, messages, "off")
            prompt = tokenizer.encode(text, return_tensors="pt", add_special_tokens=False).to(device)
            modes = {}
            for name, blocks in (("base", 1), ("spec", drafter.block_size)):
                output = dflash_generate(drafter, target, prompt, cap, stop_token_ids(target, tokenizer),
                                         temperature=0, block_size=blocks, return_stats=True)
                tokens = output.output_ids[0, prompt.shape[1]:]
                completion = tokenizer.decode(tokens, skip_special_tokens=True)
                modes[name] = {"tokens": len(tokens), "text": completion,
                               "sha256": hashlib.sha256(completion.encode()).hexdigest()}
            records.append({"row": row["row"], **modes})
            print(f"Greedy smoke comparison {len(records)}/{len(rows)} finished", flush=True)
        peak = dict(memory)

    write_json(LOCAL / "transformers-greedy.json", records)
    write_json(ROOT / "transformers-smoke.json", {
        "greedy_prompts": len(records), "max_new_tokens": cap, "precision": str(target.dtype),
        "greedy_different": sum(row["base"]["text"] != row["spec"]["text"] for row in records),
        "gpu_memory": peak,
        "software": {name: importlib.metadata.version(name) for name in ("dflash", "torch", "transformers")},
        "records": [{"row": row["row"], "base_sha256": row["base"]["sha256"],
                     "spec_sha256": row["spec"]["sha256"]} for row in records],
    })


if __name__ == "__main__":
    main()
