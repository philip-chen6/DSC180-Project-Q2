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
    run["kernel_evidence"] = list(dict.fromkeys(line.split("] ")[-1] for line in text.splitlines()
                                  if re.search(r"NVFP4.*kernel|NvFp4.*Kernel|quantization as part", line, re.I)))
    if not path.is_file():
        return run

    archive = (OUTPUT / f"{tag}-outputs.jsonl").read_bytes()
    groups = [json.loads(line) for line in archive.splitlines()]
    if len(groups) < run["completed_problems"]:
        raise ValueError(f"Archive for {tag} lost completed problem groups")
    if len(groups) > run["completed_problems"]:
        # A deadline can land after writing raw outputs and before publishing the wave summary.
        lines = archive.splitlines(keepends=True)
        archive = b"".join(lines[:run["completed_problems"]])
        groups = groups[:run["completed_problems"]]
    if hashlib.sha256(archive).hexdigest() != run["raw_sha256"]:
        raise ValueError(f"Archive checksum differs from the saved summary for {tag}")
    assert [group["row"] for group in groups] == run["selected_rows"]
    assert all(len(group["samples"]) == run["settings"]["samples"] for group in groups)
    if "metrics" in run:
        assert summarize_samples(groups, run["settings"]["cap"]) == run["metrics"]
        assert run["metrics"]["generated_tokens"] / run["generation_seconds"] == run["tokens_per_second"]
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
    write_json(ROOT / "followup-results.json", {"runs": runs, "throughput_pairs": pairs})
    for tag, run in runs.items():
        print(tag, run.get("completed_problems", 0), run["exit_code"], flush=True)


if __name__ == "__main__":
    main()
