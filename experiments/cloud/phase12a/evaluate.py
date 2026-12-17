"""Compare pretrained and full-trained LoRA checkpoints on the held-out split."""

import argparse
from pathlib import Path
from time import perf_counter

from src.bridge_inspection.vision.decomposed import parse_answer
from .conversion import QUESTIONS, question
from .model_io import check_gpu, load_base, predict, prepared_image
from .prepare import digest, materialize, read_json, write_json


def decision_count(pairs):
    count = dict(tp=0, fp=0, fn=0, tn=0, unknown_reference=0, abstained_positive=0, abstained_negative=0)
    for expected, predicted in pairs:
        if expected is None:
            count["unknown_reference"] += 1
        elif expected == "Yes":
            count["tp" if predicted == "yes" else "fn"] += 1
            count["abstained_positive"] += int(predicted == "uncertain")
        elif predicted == "uncertain":
            count["abstained_negative"] += 1
        else:
            count["fp" if predicted == "yes" else "tn"] += 1
    return count


def rates(count):
    tp, fp, fn, tn = (count[key] for key in ("tp", "fp", "fn", "tn"))
    known = tp + fp + fn + tn + count["abstained_negative"]
    abstained = count["abstained_positive"] + count["abstained_negative"]
    return count | {"precision": tp / (tp + fp) if tp + fp else None,
                    "recall": tp / (tp + fn) if tp + fn else None,
                    "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
                    "coverage": (known - abstained) / known if known else None,
                    "known_reference": known, "abstained_known_reference": abstained}


def no_target(values):
    if "yes" in values:
        return "no"
    return "yes" if all(value == "no" for value in values) else "uncertain"


def score(rows):
    counts = {label: decision_count((r["reference"][label], r["predictions"][label]) for r in rows) for label in QUESTIONS}
    micro = rates({key: sum(c[key] for c in counts.values()) for key in next(iter(counts.values()))})
    per_class = {label: rates(count) for label, count in counts.items()}
    f1s = [metric["f1"] for metric in per_class.values() if metric["f1"] is not None]
    complete = [row for row in rows if all(value is not None for value in row["reference"].values())]
    exact = sum(all(answer.lower() == row["predictions"][label] for label, answer in row["reference"].items()) for row in complete)

    def negative_pair(row):
        expected = no_target([value.lower() if value else "uncertain" for value in row["reference"].values()])
        return (None if expected == "uncertain" else expected.title(), no_target(list(row["predictions"].values())))

    return {"per_class": per_class, "micro": micro, "macro_f1": sum(f1s) / len(f1s) if f1s else None,
            "macro_f1_defined_classes": len(f1s), "no_visible_target_damage": rates(decision_count(map(negative_pair, rows))),
            "exact_match": exact / len(complete) if complete else None, "exact_match_count": exact,
            "exact_match_denominator_fully_labeled": len(complete), "partially_unknown_reference_images": len(rows) - len(complete),
            "mean_image_seconds": sum(row["seconds"] for row in rows) / len(rows) if rows else None,
            "peak_allocated_bytes": max((row["peak_allocated_bytes"] for row in rows), default=None),
            "total_images": len(rows)}


def assess_test(processor, model, rows, root, config, captures):
    import torch

    with torch.inference_mode():
        for row in rows:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = perf_counter()
            raw, decisions, validity = {}, {}, {}
            with prepared_image(root / row["image_path"], config) as image:
                for label in QUESTIONS:
                    prompt = question(label)
                    response = predict(processor, model, image, prompt, config)
                    answer = parse_answer(label, prompt, response)
                    raw[label], decisions[label], validity[label] = response, answer.answer, answer.response_status
            torch.cuda.synchronize()
            captures.append({"image_id": row["image_id"], "sha256": row["sha256"], "reference": row["targets"],
                             "predictions": decisions, "raw_responses": raw, "response_status": validity,
                             "seconds": perf_counter() - started, "peak_allocated_bytes": torch.cuda.max_memory_allocated()})


def assess_severity_references(processor, model, rows, references, root, config, adapter_sha=None):
    import torch
    from experiments.cloud.phase12b.hosted import DamageBackend, inspect
    from experiments.cloud.phase12b.review import severity_metrics

    captured = []
    backend = DamageBackend(processor, model, config, adapter_sha)
    for row in rows:
        if row["image_id"] not in references:
            continue
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        report = inspect(backend, root / row["image_path"])
        torch.cuda.synchronize()
        captured.append({"image_id": row["image_id"], "reference": references[row["image_id"]],
                         "predicted": report["visual_severity"]["level"], "assessment": report["visual_severity"],
                         "visual_extent": report["visual_extent"], "seconds": perf_counter() - started,
                         "peak_allocated_bytes": torch.cuda.max_memory_allocated()})
    return {"rows": captured, "metrics": severity_metrics(captured)}


def run(root, training_dir, cache, output, severity_references=None):
    import torch
    from peft import PeftModel

    training = read_json(training_dir / "training_results.json")
    manifest = root / "split_manifest.json"
    if training["status"] != "passed" or training["mode"] != "full" or training["manifest_sha256"] != digest(manifest.read_bytes()):
        raise ValueError("Evaluation requires the completed full-training run for this split manifest.")
    config = training["config"]
    rows = [row for row in read_json(manifest)["rows"] if row["split"] == "test"]
    references = {}
    if severity_references:
        from experiments.cloud.phase12b.review import load_verified
        references = load_verified(severity_references, rows)
    if not rows:
        raise ValueError("No held-out test images.")
    if output.exists():
        raise FileExistsError("Choose a fresh evaluation result file.")
    outputs = {"status": "incomplete", "config": config, "manifest_sha256": training["manifest_sha256"],
               "training_epochs": training["epochs"], "adapter": training["best_adapter"],
               "pretrained": {"images": []}, "fine_tuned": {"images": []},
               "severity_evaluation": "verified_references" if references else "no_verified_references"}
    try:
        outputs["environment"] = check_gpu(config)
        materialize(rows, root)
        torch.cuda.reset_peak_memory_stats()
        processor, base = load_base(config, cache)
        torch.cuda.synchronize()
        outputs["model_load_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        assess_test(processor, base.eval(), rows, root, config, outputs["pretrained"]["images"])
        if references:
            outputs["pretrained"]["severity"] = assess_severity_references(processor, base, rows, references, root, config)
        adapter = training_dir / training["best_adapter"]
        adapter_sha = digest((adapter / "adapter_model.safetensors").read_bytes())
        recorded_sha = next((item.get("adapter_sha256") for item in training["epochs"]
                             if item.get("adapter") == adapter.name), None)
        if recorded_sha and adapter_sha != recorded_sha:
            raise ValueError("Adapter weights do not match the completed training report.")
        outputs["adapter_sha256"] = adapter_sha
        tuned = PeftModel.from_pretrained(base, adapter, is_trainable=False).eval()
        assess_test(processor, tuned, rows, root, config, outputs["fine_tuned"]["images"])
        if references:
            outputs["fine_tuned"]["severity"] = assess_severity_references(processor, tuned, rows, references, root, config, adapter_sha)
        for cohort in ("pretrained", "fine_tuned"):
            outputs[cohort]["metrics"] = score(outputs[cohort]["images"])
        outputs["status"] = "completed"
    except Exception as exc:
        outputs["failure"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        write_json(output, outputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "training-dir", "cache", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--severity-references", type=Path)
    args = parser.parse_args()
    run(args.dataset, args.training_dir, args.cache, args.output, args.severity_references)
