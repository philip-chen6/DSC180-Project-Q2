"""Record Hub revisions, scan dataset references, and select fixed workloads."""

import argparse
from functools import cache
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import traceback

from huggingface_hub import HfApi, hf_hub_download, snapshot_download


ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / "local"
MODELS = {
    "target": "Qwen/Qwen3.5-4B",
    "draft": "z-lab/Qwen3.5-4B-DFlash",
    "fallback_target": "Qwen/Qwen3-4B",
    "fallback_draft": "z-lab/Qwen3-4B-DFlash-b16",
}
DATASETS = {
    "dapo": "BytedTsinghua-SIA/DAPO-Math-17k",
    "aime24": "HuggingFaceH4/aime_2024",
    "aime25": "MathArena/aime_2025",
    "math500": "HuggingFaceH4/MATH-500",
}
SEED = 42


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def models(download):
    path = ROOT / "models.json"
    if path.exists():
        records = read_json(path)
    else:
        records = {}
        for key, repo in MODELS.items():
            try:
                info = HfApi().model_info(repo, files_metadata=True)
                weights = {f.rfilename: f.size for f in info.siblings if f.rfilename.endswith(".safetensors")}
                if not weights or any(value is None for value in weights.values()):
                    raise ValueError(f"No complete safetensors metadata for {repo}")
                records[key] = {"repo": repo, "revision": info.sha, "weight_bytes": sum(weights.values()),
                                "weight_files": weights, "safetensors_parameters": getattr(info.safetensors, "total", None)}
            except Exception:
                records[key] = {"repo": repo, "error": traceback.format_exc()}
            write_json(path, records)
    for key in download:
        record = records[key]
        snapshot = snapshot_download(record["repo"], revision=record["revision"],
                                     allow_patterns=["*.json", "*.model", "*.txt", "*.jinja", "*.safetensors", "*.py"])
        print(f"{key} {snapshot}", flush=True)


@cache
def parse_reference(answer):
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse

    expression = answer.strip().strip("$")
    if not expression:
        return []
    return parse(f"${expression}$", extraction_config=[LatexExtractionConfig(), ExprExtractionConfig()],
                 fallback_mode="no_fallback")


def normalize_problem(text):
    return " ".join(text.split())


def problem_fields(dataset, row):
    if dataset == "dapo":
        text = "\n".join(message["content"] for message in row["prompt"] if message["role"] == "user")
        if text.startswith("Solve the following math problem step by step."):
            _, separator, remainder = text.partition("\n\n")
            if separator:
                text = remainder
        text = text.split("\n\nRemember to put your answer on its own line", 1)[0]
        return text, row["reward_model"]["ground_truth"]
    fields = {key.lower(): value for key, value in row.items()}
    question = fields.get("problem", fields.get("question"))
    answer = fields["answer"]
    if not isinstance(question, str):
        raise ValueError(f"No question/problem string in {dataset}, columns {list(row)}")
    return question, answer


def scan_dataset(key, repo):
    import pyarrow.parquet as pq

    info = HfApi().dataset_info(repo, files_metadata=True)
    paths = sorted(f.rfilename for f in info.siblings if f.rfilename.endswith(".parquet"))
    if not paths:
        raise ValueError(f"No Parquet files in the pinned {repo} tree")
    unique = {}
    counts = {"rows": 0, "parsed_rows": 0, "conflicting_reference_rows": 0}
    files, failures = [], []
    for path in paths:
        filename = hf_hub_download(repo, path, revision=info.sha, repo_type="dataset")
        table = pq.ParquetFile(filename)
        files.append({"path": path, "rows": table.metadata.num_rows, "bytes": Path(filename).stat().st_size,
                      "schema": table.schema_arrow.names})
        for batch in table.iter_batches(batch_size=4096):
            for row in batch.to_pylist():
                problem, answer = problem_fields(key, row)
                answer = str(answer) if answer is not None else ""
                index = counts["rows"]
                counts["rows"] += 1
                parsed = bool(parse_reference(answer))
                counts["parsed_rows"] += int(parsed)
                if not parsed and len(failures) < 5:
                    failures.append({"row": index, "answer": answer})
                normalized = normalize_problem(problem)
                item = {"row": index, "problem": problem, "answer": answer,
                        "problem_sha256": hashlib.sha256(normalized.encode()).hexdigest()}
                previous = unique.setdefault(normalized if key == "dapo" else index, item)
                counts["conflicting_reference_rows"] += int(previous["answer"] != answer)
    selected = list(unique.values())
    if key == "dapo":
        selected = random.Random(SEED).sample(selected, 64)
    write_json(LOCAL / f"{key}-questions.json", selected)
    return {"repo": repo, "revision": info.sha, "files": files, **counts,
            "unique_problems": len(unique) if key == "dapo" else None,
            "reference_parse_fraction": counts["parsed_rows"] / counts["rows"],
            "parse_failure_examples": failures,
            "selection": [{"row": item["row"], "problem_sha256": item["problem_sha256"]} for item in selected]}


def data():
    path = ROOT / "data.json"
    report = read_json(path) if path.exists() else {
        "math_verify_version": importlib.metadata.version("math-verify"), "selection_seed": SEED, "datasets": {},
    }
    for key, repo in DATASETS.items():
        previous = report["datasets"].get(key, {})
        if "rows" in previous and (LOCAL / f"{key}-questions.json").exists():
            continue
        try:
            report["datasets"][key] = scan_dataset(key, repo)
            result = report["datasets"][key]
            print(key, result["rows"], result["unique_problems"], result["parsed_rows"], flush=True)
        except Exception:
            report["datasets"][key] = {"repo": repo, "error": traceback.format_exc()}
            print(report["datasets"][key]["error"], flush=True)
        write_json(path, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["data", "models"])
    parser.add_argument("--download", nargs="*", choices=MODELS, default=[])
    args = parser.parse_args()
    if args.phase == "models":
        models(args.download)
    else:
        data()
