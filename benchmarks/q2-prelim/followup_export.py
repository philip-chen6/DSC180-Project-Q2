"""Validate the length/throughput artifacts and collect exact runtime evidence."""

import hashlib
import json
import re

from followup import OUTPUT, summarize_samples
from prepare import ROOT, read_json, write_json


def load_run(log):
    tag = log.stem
    raw_log = log.read_bytes()
    text = raw_log.decode("utf-8", errors="replace")
    path = OUTPUT / f"{tag}.json"
    status_path = OUTPUT / f"{tag}.exit"
    status = int(status_path.read_text()) if status_path.is_file() else None
    run = read_json(path) if path.is_file() else {}
    capacity = re.findall(r"Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x", text)
    run["vllm_reported_capacity"] = [{"context_tokens": int(cap.replace(",", "")), "sequences": float(value)}
                                     for cap, value in capacity]
    run["exit_code"] = status
    run["log_sha256"] = hashlib.sha256(raw_log).hexdigest()
    run["errors"] = list(dict.fromkeys(re.findall(
        r"(?:^|\]\s+)((?:\w+\.)*\w*(?:Error|Exception): .+)$", text, re.MULTILINE)))
    host_errors = OUTPUT / f"{tag}.host-errors.txt"
    if host_errors.is_file():
        run["host_errors"] = host_errors.read_text(encoding="utf-8-sig").splitlines()
    if status and not run["errors"]:
        run["last_log_lines"] = [line for line in text.splitlines() if line.strip()][-6:]
    kernel_pattern = r"Using \w*NvFp4LinearKernel for NVFP4 GEMM|Building JIT module fp4_gemm_cutlass_sm120"
    run["kernel_evidence"] = list(dict.fromkeys(line.split("] ")[-1] for line in text.splitlines()
                                                  if re.search(kernel_pattern, line)))
    run["math_verify_warnings"] = {
        "parse_timeouts": len(re.findall(r"^Timeout during parsing:", text, re.MULTILINE)),
        "verification_timeouts": len(re.findall(r"^Timeout during verification:", text, re.MULTILINE)),
    }
    if not path.is_file():
        return run

    lines = (OUTPUT / f"{tag}-outputs.jsonl").read_bytes().splitlines(keepends=True)
    if len(lines) < run["completed_problems"]:
        raise ValueError(f"Archive for {tag} lost completed problem groups")
    # The next wave may already be writing when exporting an in-progress or timed-out run.
    lines = lines[:run["completed_problems"]]
    archive = b"".join(lines)
    groups = [json.loads(line) for line in lines]
    if hashlib.sha256(archive).hexdigest() != run["raw_sha256"]:
        raise ValueError(f"Archive checksum differs from the saved summary for {tag}")
    assert [group["row"] for group in groups] == run["selected_rows"]
    assert all(len(group["samples"]) == run["settings"]["samples"] for group in groups)
    if "metrics" in run:
        assert summarize_samples(groups, run["settings"]["cap"]) == run["metrics"]
        assert run["metrics"]["generated_tokens"] / run["generation_seconds"] == run["tokens_per_second"]
        texts = [sample["text"] for group in groups for sample in group["samples"]]
        run["thinking_tags"] = {
            "outputs_with_opening_tag": sum(bool(re.search(r"<think\s*>", text, re.I)) for text in texts),
            "outputs_with_closing_tag": sum(bool(re.search(r"</think\s*>", text, re.I)) for text in texts),
        }
        if "first_16" in run:
            assert summarize_samples(groups[:16], run["settings"]["cap"]) == run["first_16"]
    return run


def main():
    runs = {log.stem: load_run(log) for log in sorted(OUTPUT.glob("*.log"))}
    pairs = {}
    for family in ("qwen35", "qwen3"):
        base, spec = (f"{family}-long-{mode}" for mode in ("base", "spec"))
        if not all(runs.get(tag, {}).get("complete") and runs[tag]["exit_code"] == 0 for tag in (base, spec)):
            continue
        first, second = runs[base], runs[spec]
        for field in ("selected_rows", "target", "prompt_token_sha256", "batch_invariant"):
            if first[field] != second[field]:
                raise ValueError(f"Unmatched {field} in {family} throughput pair")
        first_settings, second_settings = ({k: v for k, v in run["settings"].items() if k not in ("tag", "spec")}
                                           for run in (first, second))
        assert first_settings == second_settings
        pairs[family] = {"baseline_run": base, "speculative_run": spec,
                         "speedup": second["tokens_per_second"] / first["tokens_per_second"]}
    report = {"runs": runs, "throughput_pairs": pairs}
    bf16_tag = "qwen35-precision-bf16-eager"
    nvfp4_tag = "qwen35-length-base"
    bf16, nvfp4 = runs.get(bf16_tag, {}), runs.get(nvfp4_tag, {})
    if bf16.get("exit_code") == 0 and "first_16" in nvfp4:
        assert bf16["selected_rows"] == nvfp4["selected_rows"][:16]
        for field in ("tokenizer", "temperature", "top_p", "seed_rule", "batch_invariant"):
            assert bf16[field] == nvfp4[field], f"Precision comparison mismatches {field}"
        for field in ("family", "mode", "samples", "cap", "context", "thinking", "offset", "wave"):
            assert bf16["settings"][field] == nvfp4["settings"][field], f"Precision comparison mismatches {field}"
        report["qwen35_precision_pair"] = {
            "bf16_run": bf16_tag, "nvfp4_run": nvfp4_tag, "selected_rows": bf16["selected_rows"],
            "bf16": bf16["metrics"], "nvfp4": nvfp4["first_16"],
        }
    write_json(ROOT / "followup-results.json", report)
    for tag, run in runs.items():
        print(tag, run.get("completed_problems", 0), run["exit_code"], flush=True)


if __name__ == "__main__":
    main()
