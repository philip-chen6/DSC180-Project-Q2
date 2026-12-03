"""Verify saved outputs and collect engine-reported concurrency and errors."""

import hashlib
import json
import math
import re

from measure import ACCEPTED, DRAFTS, score, summarize
from prepare import LOCAL, ROOT, read_json, write_json


def audit_run(tag, exit_code, log):
    record = {"exit_code": exit_code, "log_sha256": hashlib.sha256(log.read_bytes()).hexdigest()}
    text = log.read_text(encoding="utf-8", errors="replace")
    capacities = re.findall(r"Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x", text)
    record["reported_concurrency"] = [{"context_tokens": int(context.replace(",", "")), "sequences": float(count)}
                                      for context, count in capacities]
    if exit_code:
        errors = re.findall(r"(?:^|\]\s+)((?:\w+\.)*\w*(?:Error|Exception): .+)$", text, re.MULTILINE)
        record["errors"] = list(dict.fromkeys(errors)) or text.splitlines()[-12:]
        return record

    source = ROOT / f"{tag}.json"
    run = read_json(source)
    archive = (LOCAL / f"{tag}-outputs.jsonl").read_bytes()
    assert hashlib.sha256(archive).hexdigest() == run["archive_sha256"]
    groups = [json.loads(line) for line in archive.splitlines()]
    args = run["settings"]
    assert [group["row"] for group in groups] == run["selected_rows"]
    questions = read_json(LOCAL / f"{args['dataset']}-questions.json")
    assert len(groups) == args["problems"]
    for group, question in zip(groups, questions):
        assert (group["row"], group["answer"]) == (question["row"], question["answer"])
        assert len(group["samples"]) == args["samples"]
        for sample in group["samples"]:
            sample["correct"] = score(group["answer"], sample["text"])
    assert summarize(groups, args["max_tokens"]) == run["metrics"]
    if "first_16_matched" in run:
        assert summarize(groups[:16], args["max_tokens"]) == run["first_16_matched"]
    assert math.isclose(run["output_tokens_per_second"], run["metrics"]["generated_tokens"] / run["wall_time_s"])
    assert run["gpu_memory"]["peak_device_bytes"] >= run["gpu_memory"]["pre_engine_bytes"]
    if args["spec"]:
        counters = run["counters"]
        assert counters[DRAFTS] > 0 and counters[ACCEPTED] >= 0
        assert run["mean_acceptance_length"] == 1 + counters[ACCEPTED] / counters[DRAFTS]
    record["result"] = source.name
    record["archive_sha256"] = run["archive_sha256"]
    record["audited_samples"] = run["metrics"]["samples"]
    return record


def main():
    report = {"runs": {}, "dflash_comparisons": {}}
    for path in sorted(LOCAL.glob("*.exit")):
        tag = path.stem
        report["runs"][tag] = audit_run(tag, int(path.read_text()), LOCAL / f"{tag}.log")
        print(tag, report["runs"][tag].get("audited_samples", "failure recorded"), flush=True)

    for precision in ("fp8", "bf16"):
        base, spec = (f"dflash-{precision}-{mode}" for mode in ("base", "spec"))
        if not all(report["runs"].get(tag, {}).get("result") for tag in (base, spec)):
            continue
        baseline, speculative = (read_json(ROOT / f"{tag}.json") for tag in (base, spec))
        base_settings, spec_settings = ({key: val for key, val in run["settings"].items() if key not in ("tag", "spec")}
                                        for run in (baseline, speculative))
        assert base_settings == spec_settings and baseline["model"] == speculative["model"]
        assert baseline["selected_rows"] == speculative["selected_rows"]
        greedy_base, greedy_spec = (read_json(LOCAL / f"{tag}-greedy.json") for tag in (base, spec))
        assert len(greedy_base) == len(greedy_spec) == 3
        for run, strings in ((baseline, greedy_base), (speculative, greedy_spec)):
            assert [item["row"] for item in run["greedy"]] == run["selected_rows"][:3]
            assert [item["text_sha256"] for item in run["greedy"]] == [hashlib.sha256(text.encode()).hexdigest()
                                                                    for text in strings]
        differences = []
        for metadata, one, two in zip(baseline["greedy"], greedy_base, greedy_spec, strict=True):
            if one != two:
                first = next((i for i, (a, b) in enumerate(zip(one, two)) if a != b), min(len(one), len(two)))
                differences.append({"row": metadata["row"], "first_different_character": first,
                                    "baseline_sha256": hashlib.sha256(one.encode()).hexdigest(),
                                    "speculative_sha256": hashlib.sha256(two.encode()).hexdigest()})
        report["dflash_comparisons"][precision] = {
            "baseline": base, "speculative": spec, "greedy_checked": len(greedy_base),
            "greedy_different": len(differences), "differences": differences,
            "speedup": speculative["output_tokens_per_second"] / baseline["output_tokens_per_second"],
        }
    write_json(ROOT / "gpu-audit.json", report)


if __name__ == "__main__":
    main()
