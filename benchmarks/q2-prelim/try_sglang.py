"""Try the matched Qwen3.5 DFlash workload through SGLang's offline engine."""

import argparse
import importlib.metadata
from pathlib import Path
from time import perf_counter

from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from measure import device_memory, score, summarize
from prepare import LOCAL, ROOT, SEED, read_json, write_json


def run(mode):
    from sglang import Engine

    models = read_json(ROOT / "models.json")
    target = models["target"]
    draft = models["draft"]
    draft_settings = {}
    if mode == "spec":
        config_path = Path(hf_hub_download(draft["repo"], "config.json", revision=draft["revision"], local_files_only=True))
        draft_settings = {"speculative_algorithm": "DFLASH", "speculative_draft_model_path": str(config_path.parent),
                          "speculative_dflash_block_size": 8, "speculative_draft_attention_backend": "triton"}
    settings = {"model_path": target["repo"], "revision": target["revision"], "quantization": "fp8",
                "dtype": "bfloat16", "context_length": 4608, "mem_fraction_static": 0.82,
                "max_running_requests": 8, "chunked_prefill_size": 512, "attention_backend": "triton",
                "mamba_radix_cache_strategy": "extra_buffer", "random_seed": SEED, **draft_settings}
    print(settings, flush=True)
    tokenizer = AutoTokenizer.from_pretrained(target["repo"], revision=target["revision"])
    rows = read_json(LOCAL / "dapo-questions.json")[:32]
    prompts = [tokenizer.apply_chat_template(
        [{"role": "user", "content": row["problem"] + "\n\nPut the final answer in \\boxed{}."}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False) for row in rows]

    with device_memory() as memory:
        engine = Engine(**settings)
        try:
            engine.generate("Write a short greeting.", {"temperature": 0, "max_new_tokens": 32})
            print("SGLang warmup completed", flush=True)
            start = perf_counter()
            outputs = engine.generate(prompts, {"temperature": 1.0, "top_p": 1.0, "max_new_tokens": 4096})
            wall_time = perf_counter() - start
            peak = dict(memory)
            write_json(LOCAL / f"sglang-{mode}-outputs.json", outputs)
            print("SGLang 32 sampled completions saved", flush=True)
            greedy = engine.generate(prompts[:3], {"temperature": 0, "max_new_tokens": 4096})
            write_json(LOCAL / f"sglang-{mode}-greedy.json", [item["text"] for item in greedy])
        finally:
            engine.shutdown()

    stats, counts = [], []
    for row, output in zip(rows, outputs, strict=True):
        info = output["meta_info"]
        sample = {"tokens": info["completion_tokens"], "correct": score(row["answer"], output["text"])}
        stats.append({"row": row["row"], "samples": [sample]})
        counts.append(info.get("spec_verify_ct"))
    result = summarize(stats, 4096)
    verifications = sum(counts) if all(count is not None for count in counts) else None
    write_json(ROOT / f"sglang-{mode}.json", {
        "settings": settings, "selected_rows": [row["row"] for row in rows],
        "metrics": result, "gpu_memory": peak, "wall_time_s": wall_time,
        "output_tokens_per_second": result["generated_tokens"] / wall_time,
        "spec_verify_count": verifications,
        "mean_acceptance_length": result["generated_tokens"] / verifications if verifications else None,
        "software": {name: importlib.metadata.version(name) for name in ("sglang", "torch", "transformers")},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("base", "spec"))
    run(parser.parse_args().mode)
