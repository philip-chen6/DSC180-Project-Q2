"""Benchmark isolated vLLM engines on the pinned Q2 prompt sets."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import platform
import re
import statistics
import subprocess
from threading import Event, Thread
from time import perf_counter

import numpy as np

from prepare import LOCAL, ROOT, SEED, parse_reference, read_json, write_json


DRAFTS = "vllm:spec_decode_num_drafts"
PROPOSED = "vllm:spec_decode_num_draft_tokens"
ACCEPTED = "vllm:spec_decode_num_accepted_tokens"


@contextmanager
def device_memory():
    import pynvml

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    stop = Event()
    peak = {"pre_engine_bytes": pynvml.nvmlDeviceGetMemoryInfo(handle).used}
    peak["peak_device_bytes"] = peak["pre_engine_bytes"]

    def sample():
        while not stop.is_set():
            peak["peak_device_bytes"] = max(peak["peak_device_bytes"], pynvml.nvmlDeviceGetMemoryInfo(handle).used)
            stop.wait(0.1)

    thread = Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield peak
    finally:
        stop.set()
        thread.join()
        pynvml.nvmlShutdown()


def counters(engine):
    result = defaultdict(float)
    for metric in engine.get_metrics():
        if metric.name in (DRAFTS, PROPOSED, ACCEPTED):
            result[metric.name] += metric.value
    return result


def score(answer, text):
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

    reference = parse_reference(answer)
    # Prevent an unfinished derivation's last number from counting as an answer.
    if not reference or not re.search(r"\\boxed\s*\{", text):
        return False
    prediction = parse(text, extraction_config=[LatexExtractionConfig(boxed_match_priority=0), ExprExtractionConfig()],
                       extraction_mode="first_match", fallback_mode="no_fallback")
    return bool(prediction and verify(reference, prediction))


def summarize(groups, max_tokens):
    lengths = [sample["tokens"] for group in groups for sample in group["samples"]]
    correct = [sum(sample["correct"] for sample in group["samples"]) for group in groups]
    mixed = sum(0 < count < len(group["samples"]) for count, group in zip(correct, groups))
    capped = sum(length == max_tokens for length in lengths)
    return {"problems": len(groups), "samples": len(lengths), "correct": sum(correct),
            "accuracy": sum(correct) / len(lengths), "mixed_groups": mixed,
            "mixed_group_fraction": mixed / len(groups) if len(groups[0]["samples"]) > 1 else None,
            "length_tokens": {"median": statistics.median(lengths), "mean": statistics.mean(lengths),
                              "p90": float(np.percentile(lengths, 90)), "p95": float(np.percentile(lengths, 95)),
                              "max": max(lengths)}, "cap_hits": capped, "cap_fraction": capped / len(lengths),
            "generated_tokens": sum(lengths)}


def generate(engine, prompts, rows, args):
    from vllm import SamplingParams

    parameters = [SamplingParams(n=args.samples, temperature=args.temperature, top_p=1.0,
                                 max_tokens=args.max_tokens, seed=SEED + row["row"]) for row in rows]
    waves = (range(i, min(i + args.wave, len(rows))) for i in range(0, len(rows), args.wave))
    output_path = LOCAL / f"{args.tag}-outputs.jsonl"
    raw, wall_time = [], 0.0
    with output_path.open("w", encoding="utf-8") as output:
        for wave in waves:
            start = perf_counter()
            result = engine.generate([prompts[i] for i in wave], [parameters[i] for i in wave], use_tqdm=False)
            wall_time += perf_counter() - start
            for i, request in zip(wave, result, strict=True):
                samples = [{"text": item.text, "tokens": len(item.token_ids), "finish_reason": item.finish_reason}
                           for item in request.outputs]
                if len(samples) != args.samples:
                    raise RuntimeError(f"vLLM returned {len(samples)} samples instead of {args.samples}")
                group = {"row": rows[i]["row"], "answer": rows[i]["answer"], "samples": samples}
                output.write(json.dumps(group, ensure_ascii=False) + "\n")
                raw.append(group)
            output.flush()
            print(f"Completed {len(raw)}/{len(rows)} problems", flush=True)
    return raw, wall_time, hashlib.sha256(output_path.read_bytes()).hexdigest()


def run(args, memory):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    models = read_json(ROOT / "models.json")
    model = models["target"]
    rows = read_json(LOCAL / f"{args.dataset}-questions.json")[:args.problems]
    if len(rows) != args.problems:
        raise ValueError(f"Requested {args.problems} problems and loaded {len(rows)}")
    tokenizer = AutoTokenizer.from_pretrained(model["repo"], revision=model["revision"])
    text = [tokenizer.apply_chat_template(
        [{"role": "user", "content": row["problem"] + "\n\nPut the final answer in \\boxed{}."}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False) for row in rows]
    token_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    longest = max(map(len, token_ids))
    prompts = [TokensPrompt(prompt_token_ids=ids) for ids in token_ids]
    if longest + args.max_tokens > args.context:
        raise ValueError(f"Prompt length {longest} plus budget {args.max_tokens} exceeds context {args.context}")

    spec = None
    if args.spec:
        draft = models["draft"]
        spec = {"method": "dflash", "model": draft["repo"], "revision": draft["revision"],
                "num_speculative_tokens": args.spec_tokens}
    engine = LLM(model=model["repo"], revision=model["revision"], dtype="bfloat16",
                 quantization="fp8" if args.precision == "fp8" else None, language_model_only=True,
                 max_model_len=args.context, gpu_memory_utilization=args.utilization, seed=SEED,
                 max_num_seqs=args.max_seqs, max_num_batched_tokens=args.max_batched_tokens,
                 speculative_config=spec, disable_log_stats=not args.spec, enforce_eager=args.eager)
    engine.generate(["Write a short greeting."], SamplingParams(temperature=0, max_tokens=32), use_tqdm=False)
    before = counters(engine) if args.spec else {}
    raw, wall_time, archive_hash = generate(engine, prompts, rows, args)
    after = counters(engine) if args.spec else {}
    delta = {key: value - before.get(key, 0) for key, value in after.items()}
    measured_memory = dict(memory)
    greedy = []
    if args.greedy:
        results = engine.generate(prompts[:3], SamplingParams(temperature=0, max_tokens=args.max_tokens), use_tqdm=False)
        for row, result in zip(rows[:3], results, strict=True):
            item = result.outputs[0]
            greedy.append({"row": row["row"], "tokens": len(item.token_ids),
                           "text_sha256": hashlib.sha256(item.text.encode()).hexdigest()})
        write_json(LOCAL / f"{args.tag}-greedy.json", [result.outputs[0].text for result in results])

    for group in raw:
        for sample in group["samples"]:
            sample["correct"] = score(group["answer"], sample["text"])
    stats = summarize(raw, args.max_tokens)
    report = {"settings": vars(args), "model": model, "speculative_config": spec,
              "non_thinking": True, "longest_prompt_tokens": longest,
              "selected_rows": [row["row"] for row in rows], "metrics": stats, "wall_time_s": wall_time,
              "output_tokens_per_second": stats["generated_tokens"] / wall_time, "gpu_memory": measured_memory,
              "counters": delta, "mean_acceptance_length": 1 + delta[ACCEPTED] / delta[DRAFTS]
              if delta.get(DRAFTS, 0) > 0 and ACCEPTED in delta else None,
              "greedy": greedy, "archive_sha256": archive_hash,
              "software": {name: importlib.metadata.version(name) for name in
                           ("torch", "vllm", "transformers", "math-verify", "cuda-python")},
              "python": platform.python_version(), "kernel": platform.release(),
              "nvidia_smi": subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap",
                                                    "--format=csv"], text=True).strip()}
    if args.samples == 8 and len(raw) >= 16:
        report["first_16_matched"] = summarize(raw[:16], args.max_tokens)
    write_json(ROOT / f"{args.tag}.json", report)
    print(f"Saved {args.tag}.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("dataset", choices=["dapo", "math500"])
    parser.add_argument("--problems", type=int, required=True)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--precision", choices=["fp8", "bf16"], default="fp8")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--context", type=int, default=5120)
    parser.add_argument("--utilization", type=float, default=0.85)
    parser.add_argument("--max-seqs", type=int, default=16)
    parser.add_argument("--max-batched-tokens", type=int, default=4096)
    parser.add_argument("--wave", type=int, default=32)
    parser.add_argument("--spec", action="store_true")
    parser.add_argument("--spec-tokens", type=int, default=7)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--eager", action="store_true")
    arguments = parser.parse_args()
    with device_memory() as memory:
        run(arguments, memory)
