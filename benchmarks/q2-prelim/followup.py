"""Replay the Q2 DAPO cohorts at longer budgets and compare greedy token IDs."""

import argparse
import hashlib
import importlib.metadata
import itertools
import json
import os
import re
import statistics
from time import perf_counter

from math_verify import LatexExtractionConfig, parse, verify
import numpy as np

from measure import ACCEPTED, DRAFTS, counters, device_memory, score
from prepare import LOCAL, ROOT, SEED, read_json, write_json


OUTPUT = LOCAL / "nvfp4-followup"
THINK = re.compile(r"</?think\s*>", re.I)
BOX = re.compile(r"\\boxed\s*\{")
CALL = '''tokenizer.apply_chat_template(
    [{"role": "user", "content": row["problem"] + "\\n\\nPut the final answer in \\\\boxed{}."}],
    tokenize=False, add_generation_prompt=True, enable_thinking=False)'''


def template(tokenizer, row, thinking):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": row["problem"] + "\n\nPut the final answer in \\boxed{}."}],
        tokenize=False, add_generation_prompt=True, enable_thinking=thinking,
    )


def models(family, precision):
    original = read_json(ROOT / "models.json")
    base, draft = ("target", "draft") if family == "qwen35" else ("fallback_target", "fallback_draft")
    verifier = original[base] if precision != "nvfp4" else read_json(ROOT / "followup-models.json")[family]
    return original[base], verifier, original[draft]


def original_thinking():
    from transformers import AutoTokenizer

    base, _, _ = models("qwen35", "fp8")
    tokenizer = AutoTokenizer.from_pretrained(base["repo"], revision=base["revision"], local_files_only=True)
    path = LOCAL / "fp8-dapo-outputs.jsonl"
    content = path.read_bytes()
    original = read_json(ROOT / "fp8-dapo.json")
    digest = hashlib.sha256(content).hexdigest()
    if digest != original["archive_sha256"] or original["non_thinking"] is not True:
        raise ValueError("The original DAPO archive or thinking setting did not verify")
    groups = [json.loads(line) for line in content.splitlines()]
    examples = read_json(LOCAL / "dapo-questions.json")
    cap = original["settings"]["max_tokens"]
    total = [sample for group in groups for sample in group["samples"]]
    capped = [sample for sample in total if sample["tokens"] == cap]
    saved = []
    for group in groups:
        first = next(((index, sample) for index, sample in enumerate(group["samples"]) if sample["tokens"] == cap), None)
        if first:
            index, sample = first
            saved.append({"row": group["row"], "sample_index": index, "reference_answer": group["answer"], **sample})
        if len(saved) == 3:
            break
    if len(total) != original["metrics"]["samples"] or len(capped) != original["metrics"]["cap_hits"] or len(saved) != 3:
        raise ValueError("The original DAPO counts do not match its JSON summary")
    tag_ids = {tag: tokenizer.encode(tag, add_special_tokens=False) for tag in ("<think>", "</think>")}
    write_json(ROOT / "followup-original-thinking.json", {
        "source_archive_sha256": digest, "tokenizer": base["repo"], "tokenizer_revision": base["revision"],
        "chat_template_call": CALL, "enable_thinking": False,
        "template_suffix_non_thinking": template(tokenizer, examples[0], False)[-90:],
        "template_suffix_thinking": template(tokenizer, examples[0], True)[-90:],
        "tag_token_ids": tag_ids, "tag_ids_marked_special": {
            tag: [item in tokenizer.all_special_ids for item in ids] for tag, ids in tag_ids.items()},
        "archived_outputs": len(total), "outputs_with_literal_thinking_tag": sum(bool(THINK.search(s["text"])) for s in total),
        "cap": cap, "capped_outputs": len(capped),
        "capped_with_literal_thinking_tag": sum(bool(THINK.search(s["text"])) for s in capped),
        "capped_with_box_marker": sum(bool(BOX.search(s["text"])) for s in capped),
        "raw_examples": "followup-original-capped.json",
    })
    write_json(ROOT / "followup-original-capped.json", saved)


def final_text(text, prompt):
    if "</think>" in text:
        return text.rsplit("</think>", 1)[-1]
    if "<think>" in text or prompt.rstrip().endswith("<think>"):
        return ""
    return text


def parsed_box(text):
    if not BOX.search(text):
        return []
    return parse(text, extraction_config=[LatexExtractionConfig(boxed_match_priority=0)],
                 extraction_mode="first_match", fallback_mode="no_fallback")


def summarize_samples(groups, cap):
    samples = [sample for group in groups for sample in group["samples"]]
    lengths = [item["tokens"] for item in samples]
    correct = sum(item["correct"] for item in samples)
    mixed = sum(0 < sum(item["correct"] for item in group["samples"]) < len(group["samples"]) for group in groups)
    capped = sum(length == cap for length in lengths)
    return {"problems": len(groups), "samples": len(samples), "correct": correct, "accuracy": correct / len(samples),
            "mixed_groups": mixed, "mixed_fraction": mixed / len(groups) if len(groups[0]["samples"]) > 1 else None,
            "length_tokens": {"median": statistics.median(lengths), "mean": statistics.mean(lengths),
                              **{f"p{p}": float(np.percentile(lengths, p)) for p in (90, 95, 99)}, "max": max(lengths)},
            "cap_hits": capped, "capped_fraction": capped / len(samples), "generated_tokens": sum(lengths),
            "outputs_with_thinking_tag": sum(bool(THINK.search(item["text"])) for item in samples)}


def greedy_record(item, raw, prompt):
    if len(item.token_ids) != len(item.logprobs or ()):
        raise ValueError("vLLM did not return per-token logprobs for this greedy output")
    return {"token_ids": list(item.token_ids), "text": raw, "final_text": final_text(raw, prompt),
            "logprobs": [{tok: {"logprob": value.logprob, "decoded_token": value.decoded_token}
                          for tok, value in values.items()} for values in item.logprobs]}


def run(args, memory):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    original, target, draft = models(args.family, args.precision)
    all_rows = read_json(LOCAL / "dapo-questions.json")
    rows = all_rows[args.offset:args.offset + args.problems]
    if len(rows) != args.problems:
        raise ValueError("DapO subset does not contain the requested number of problems")
    tokenizer = AutoTokenizer.from_pretrained(original["repo"], revision=original["revision"])
    texts = [template(tokenizer, row, args.thinking) for row in rows]
    prompt_ids = tokenizer(texts, add_special_tokens=False)["input_ids"]
    if max(map(len, prompt_ids)) + args.cap > args.context:
        raise ValueError("The configured context cannot hold the longest prompt plus the output cap")
    prompts = [TokensPrompt(prompt_token_ids=ids) for ids in prompt_ids]
    spec = {"method": "dflash", "model": draft["repo"], "revision": draft["revision"],
            "num_speculative_tokens": args.draft_tokens} if args.spec else None
    kwargs = dict(model=target["repo"], revision=target["revision"], tokenizer=original["repo"],
                  tokenizer_revision=original["revision"], dtype="bfloat16",
                  quantization="fp8" if args.precision == "fp8" else None,
                  max_model_len=args.context, gpu_memory_utilization=args.utilization,
                  max_num_seqs=args.max_seqs, max_num_batched_tokens=args.max_batched_tokens,
                  enforce_eager=args.eager, speculative_config=spec, seed=SEED, disable_log_stats=False)
    if args.family == "qwen35":
        kwargs["language_model_only"] = True
    engine = LLM(**kwargs)
    engine.generate(["Write one sentence."], SamplingParams(temperature=0, max_tokens=32), use_tqdm=False)
    before = counters(engine) if args.spec else {}
    greedy = args.mode == "greedy"
    parameters = [SamplingParams(n=args.samples, temperature=0 if greedy else 1, top_p=1.0,
                                 max_tokens=args.cap, seed=SEED + row["row"], logprobs=5 if greedy else None)
                  for row in rows]
    output = OUTPUT / f"{args.tag}-outputs.jsonl"
    settings = {"settings": vars(args), "target": target, "tokenizer": original, "draft": draft if spec else None,
                "software": {name: importlib.metadata.version(name) for name in ("torch", "vllm", "transformers", "math-verify")},
                "batch_invariant": os.getenv("VLLM_BATCH_INVARIANT", "0"), "temperature": 0 if greedy else 1,
                "top_p": 1.0, "seed_rule": "42 + original dataset row index",
                "build_env": {name: os.environ[name] for name in ("MAX_JOBS", "FLASHINFER_NVCC_THREADS")
                              if name in os.environ},
                "prompt_token_sha256": hashlib.sha256(json.dumps(prompt_ids).encode()).hexdigest()}
    groups, time = [], 0.0
    with output.open("w", encoding="utf-8") as stream:
        for start in range(0, len(rows), args.wave):
            indexes = range(start, min(start + args.wave, len(rows)))
            started = perf_counter()
            result = engine.generate([prompts[i] for i in indexes], [parameters[i] for i in indexes], use_tqdm=False)
            time += perf_counter() - started
            for i, request in zip(indexes, result, strict=True):
                samples = []
                for item in request.outputs:
                    raw = tokenizer.decode(item.token_ids, skip_special_tokens=False)
                    if greedy:
                        samples.append(greedy_record(item, raw, texts[i]))
                    else:
                        samples.append({"text": raw, "tokens": len(item.token_ids), "finish_reason": item.finish_reason,
                                        "correct": score(rows[i]["answer"], final_text(raw, texts[i]))})
                if len(samples) != args.samples:
                    raise ValueError(f"Returned {len(samples)} of {args.samples} requested samples")
                group = {"row": rows[i]["row"], "answer": rows[i]["answer"], "samples": samples}
                stream.write(json.dumps(group, ensure_ascii=False) + "\n")
                groups.append(group)
            stream.flush()
            after = counters(engine) if args.spec else {}
            delta = {name: value - before.get(name, 0) for name, value in after.items()}
            report = dict(settings, completed_problems=len(groups), complete=len(groups) == len(rows),
                          selected_rows=[group["row"] for group in groups], generation_seconds=time,
                          gpu_memory=dict(memory), counter_delta=delta,
                          raw_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
            if not greedy:
                metrics = summarize_samples(groups, args.cap)
                report.update(metrics=metrics, tokens_per_second=metrics["generated_tokens"] / time,
                              mean_acceptance_length=(1 + delta[ACCEPTED] / delta[DRAFTS])
                              if ACCEPTED in delta and delta.get(DRAFTS, 0) > 0 else None)
                if args.offset == 0 and len(groups) >= 16:
                    report["first_16"] = summarize_samples(groups[:16], args.cap)
            write_json(OUTPUT / f"{args.tag}.json", report)
            print(f"Saved {len(groups)}/{len(rows)} problems to {args.tag}.json", flush=True)


def compare(base, spec, name):
    reports = [read_json(OUTPUT / f"{tag}.json") for tag in (base, spec)]
    if not all(report["complete"] for report in reports):
        raise ValueError("Greedy comparison needs two complete runs")
    if reports[0]["prompt_token_sha256"] != reports[1]["prompt_token_sha256"]:
        raise ValueError("Greedy prompt tokens differ")
    for key in ("target", "batch_invariant", "selected_rows", "tokenizer"):
        if reports[0][key] != reports[1][key]:
            raise ValueError(f"Greedy pair has unmatched {key}")
    settings = [{key: value for key, value in report["settings"].items() if key not in ("tag", "spec")}
                for report in reports]
    if settings[0] != settings[1] or settings[0]["mode"] != "greedy":
        raise ValueError("Greedy pair needs identical greedy sampling and engine settings")
    if reports[0]["settings"]["spec"] or not reports[1]["settings"]["spec"]:
        raise ValueError("Greedy pair needs a baseline followed by a speculative run")
    cohorts = []
    for tag, report in zip((base, spec), reports, strict=True):
        archive = (OUTPUT / f"{tag}-outputs.jsonl").read_bytes()
        if hashlib.sha256(archive).hexdigest() != report["raw_sha256"]:
            raise ValueError(f"Archive checksum differs from the saved summary for {tag}")
        cohort = [json.loads(line) for line in archive.splitlines()]
        if [group["row"] for group in cohort] != report["selected_rows"]:
            raise ValueError(f"Archive rows differ from the saved summary for {tag}")
        cohorts.append(cohort)
    differences = []
    for first, second in zip(*cohorts, strict=True):
        row = first["row"]
        if row != second["row"]:
            raise ValueError("Greedy pair has unmatched rows")
        a, b = first["samples"][0], second["samples"][0]
        if a["token_ids"] == b["token_ids"]:
            continue
        index, token_a, token_b = next((i, x, y) for i, (x, y) in enumerate(
            itertools.zip_longest(a["token_ids"], b["token_ids"])) if x != y)
        answer_a, answer_b = parsed_box(a["final_text"]), parsed_box(b["final_text"])
        record = {"row": row, "first_divergence_zero_based": index,
                  "base_token_id": token_a, "spec_token_id": token_b,
                  "base_token": a["logprobs"][index][str(token_a)] if token_a is not None else None,
                  "spec_token": b["logprobs"][index][str(token_b)] if token_b is not None else None,
                  "base_answer": str(answer_a[0]) if answer_a else None, "spec_answer": str(answer_b[0]) if answer_b else None,
                  "answers_agree": bool(verify(answer_a, answer_b) and verify(answer_b, answer_a)) if answer_a and answer_b else None}
        differences.append(record)
    write_json(ROOT / f"{name}.json", {"baseline_run": base, "speculative_run": spec, "target": reports[0]["target"],
              "batch_invariant": reports[0]["batch_invariant"], "greedy_cap": reports[0]["settings"]["cap"],
              "prompts": len(cohorts[0]), "token_sequence_mismatches": len(differences), "differences": differences})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("original-thinking")
    check = commands.add_parser("compare")
    check.add_argument("baseline")
    check.add_argument("speculative")
    check.add_argument("name")
    gpu = commands.add_parser("run")
    gpu.add_argument("tag")
    gpu.add_argument("--family", choices=("qwen35", "qwen3"), default="qwen35")
    gpu.add_argument("--precision", choices=("nvfp4", "bf16", "fp8"), default="nvfp4")
    gpu.add_argument("--mode", choices=("sample", "greedy"), default="sample")
    gpu.add_argument("--problems", type=int, required=True)
    gpu.add_argument("--offset", type=int, default=0)
    gpu.add_argument("--samples", type=int, default=1)
    gpu.add_argument("--cap", type=int, default=16384)
    gpu.add_argument("--context", type=int, default=17408)
    gpu.add_argument("--max-seqs", type=int, default=16)
    gpu.add_argument("--max-batched-tokens", type=int, default=2048)
    gpu.add_argument("--wave", type=int, default=8)
    gpu.add_argument("--utilization", type=float, default=0.85)
    gpu.add_argument("--thinking", action="store_true")
    gpu.add_argument("--spec", action="store_true")
    gpu.add_argument("--draft-tokens", type=int, default=7)
    gpu.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    if args.command == "original-thinking":
        original_thinking()
    elif args.command == "compare":
        compare(args.baseline, args.speculative, args.name)
    else:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        with device_memory() as memory:
            run(args, memory)
