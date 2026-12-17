"""Run one model at a time and resume from completed, package-bound trial files."""

from dataclasses import asdict
from datetime import datetime, timezone
import gc
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4
from zipfile import ZipFile

import torch

if __package__:
    from experiments.cloud.phase5_5.colab_pilot import ADAPTERS, DEVICE, VARIANTS, timed_cuda
    from experiments.cloud.phase5_7.qwen_adapter import ADAPTER_KEY, Qwen3VLAdapter, require_free_memory
else:
    from colab_pilot import ADAPTERS, DEVICE, VARIANTS, timed_cuda
    from qwen_adapter import ADAPTER_KEY, Qwen3VLAdapter, require_free_memory

from src.bridge_inspection.vision import inference
from src.bridge_inspection.vision.decomposed import QUESTIONS, parse_answer, summarize_answers
from src.bridge_inspection.vision.images import load_image
from src.bridge_inspection.vision.structured import parse_observation

MODELS = ADAPTERS | {ADAPTER_KEY: Qwen3VLAdapter}
REFINED = "qwen_structured_refined"
REFINED_PROMPT = """Describe only what you can see. Do not give measurements, hidden defects, safety or repair claims.
Return exactly five short lines. Use these damage labels: crack, corrosion, spalling, exposed_reinforcement, no_visible_damage, uncertain.
List confirmed visible damage labels separated by commas. Check that every defect named in Evidence is listed in Damage, and that every listed defect has visible evidence. Use no_visible_damage alone for a clear intact view. Use uncertain alone for an unclear view and explain why.
Component: ...
Damage: ...
Location: ...
Evidence: ...
Uncertainty: ...
Use none for inapplicable fields."""


def digest(data: bytes) -> str:
    return sha256(data).hexdigest()


def json_bytes(value) -> bytes:
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def read_archive(payload: bytes, names: set[str], limit: int) -> dict[str, bytes]:
    if len(payload) > limit:
        raise ValueError("Upload exceeds the expected ZIP size.")
    with ZipFile(BytesIO(payload)) as archive:
        if set(archive.namelist()) != names or len(archive.infolist()) != len(names):
            raise ValueError("Unexpected, missing, or duplicate ZIP members.")
        if sum(item.file_size for item in archive.infolist()) > limit:
            raise ValueError("Uncompressed ZIP exceeds the expected size.")
        return {name: archive.read(name) for name in sorted(names)}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def save_new(path: Path, value: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False)
    try:
        with temporary as stream:
            stream.write(json_bytes(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary.name, path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)


def make_plan(config: dict, profile: str, package_sha256: str) -> dict:
    if profile == "baseline":
        keys, modes = tuple(MODELS), VARIANTS
    elif profile == REFINED:
        keys, modes = (ADAPTER_KEY,), ("structured",)
    else:
        raise ValueError(f"Unknown profile {profile}.")
    models = {
        key: {
            "model": MODELS[key].spec.repo_id, "revision": MODELS[key].spec.revision,
            "settings": MODELS[key].settings,
            "prompts": {mode: REFINED_PROMPT if profile == REFINED else MODELS[key].prompts[mode] for mode in modes},
        } for key in keys
    }
    cases = config["cases"]
    if list(cases) != [f"image_{index:03}" for index in range(1, 10)] or len(set(cases.values())) != 9:
        raise ValueError("Expected nine distinct development image checksums.")
    return {
        "version": 1, "profile": profile, "package_sha256": package_sha256,
        "cases": cases, "models": models, "attribution": config["attribution"],
        "trials": {f"{key}__{case}__{mode}": {"model_key": key, "case_id": case, "mode": mode}
                   for key in keys for case in cases for mode in modes},
    }


class Journal:
    """One writer per Drive directory. A trial is resumable only after atomic commit."""

    def __init__(self, root: Path, plan: dict):
        self.root, self.plan = root, plan
        self.fingerprint = digest(json_bytes(plan))
        path = root / "plan.json"
        if path.exists():
            if json.loads(path.read_bytes()) != plan:
                raise ValueError("Saved plan differs from this package or prompt profile.")
        else:
            save_new(path, plan)
        self.loads = self._read("loads")
        self.trials = self._read("trials")
        for key, trial in self.trials.items():
            load = self.loads.get(trial["load_id"], {})
            expected = plan["trials"].get(key)
            if expected is None or any(trial[field] != value for field, value in expected.items()) or (
                load.get("status"), load.get("model_key"), trial["image_sha256"]
            ) != ("completed", trial["model_key"], plan["cases"][trial["case_id"]]):
                raise ValueError(f"Saved trial does not match its plan or load record: {key}.")

    def _read(self, folder: str) -> dict:
        records = {}
        for path in sorted((self.root / folder).glob("*.json")):
            record = json.loads(path.read_bytes())
            if record["plan_sha256"] != self.fingerprint or record["id"] != path.stem:
                raise ValueError(f"Saved record does not belong to this run: {path.name}.")
            records[path.stem] = record
        return records

    def commit(self, folder: str, key: str, record: dict) -> None:
        saved = record | {"id": key, "plan_sha256": self.fingerprint, "recorded_at_utc": utc_now()}
        save_new(self.root / folder / f"{key}.json", saved)
        if folder == "loads":
            self.loads[key] = saved
        if folder == "trials":
            self.trials[key] = saved

    def export(self, folder: Path) -> Path:
        path = folder / f"phase5_8_{self.plan['profile']}_{uuid4().hex[:8]}_raw.json"
        save_new(path, {"plan": self.plan, "loads": self.loads, "trials": self.trials, "events": self._read("events")})
        return path


@torch.inference_mode()
def smol_generate(processor, model, image, prompt, limit) -> tuple[str, dict]:
    inputs = inference.prepare_inputs(processor, image, prompt=prompt, device=DEVICE, image_dtype=model.dtype)
    output = model.generate(**inputs, max_new_tokens=limit, do_sample=False, num_beams=1)
    input_count = inputs["input_ids"].shape[-1]
    tokens = output[0, input_count:]
    return processor.decode(tokens, skip_special_tokens=True), {
        "input_token_count": input_count, "generated_token_count": tokens.numel(),
    }


def observe(model_key, mode, prompt, processor, model, image) -> dict:
    adapter = MODELS[model_key]
    limits = adapter.settings["max_new_tokens"]

    def generate(text, limit):
        if model_key == ADAPTER_KEY:
            return adapter.generate(processor, model, image, text, limit)
        return smol_generate(processor, model, image, text, limit)

    if mode == "decomposed":
        raw, inputs = {}, {}
        for label, _ in QUESTIONS:
            raw[label], inputs[label] = generate(prompt[label], limits["decomposed_per_question"])
        parsed = asdict(summarize_answers(tuple(parse_answer(label, question, raw[label]) for label, question in QUESTIONS)))
    else:
        raw, inputs = generate(prompt, limits[mode])
        parsed = asdict(parse_observation(raw)) if mode == "structured" else None
    return {"raw_model_response": raw, "parsed_result": parsed, "model_inputs": inputs}


def capture(package: Path, journal: Journal, cache: Path, runtime: dict) -> None:
    plan = journal.plan
    for model_key, metadata in plan["models"].items():
        waiting = [(key, trial) for key, trial in plan["trials"].items()
                   if trial["model_key"] == model_key and key not in journal.trials]
        if not waiting:
            continue
        processor = model = None
        load_id = uuid4().hex
        stage = "model_load"
        try:
            require_free_memory((7 if model_key == ADAPTER_KEY else 3) * 2**30, f"{model_key} loading")
            (processor, model), metrics = timed_cuda(lambda: MODELS[model_key].load(cache))
            journal.commit("loads", load_id, {"status": "completed", "model_key": model_key,
                                             "runtime": runtime, "model_load": metrics})
            for key, trial in waiting:
                stage = key
                case, mode = trial["case_id"], trial["mode"]
                path = package / "images" / f"{case}.jpg"
                if digest(path.read_bytes()) != plan["cases"][case]:
                    raise ValueError(f"Image checksum mismatch for {case}.")
                image, original = load_image(path)
                image.info.clear()
                require_free_memory(3 * 2**29, f"{model_key} generation")
                result, metrics = timed_cuda(lambda: observe(model_key, mode, metadata["prompts"][mode], processor, model, image))
                journal.commit("trials", key, trial | result | {
                    "inference": metrics, "load_id": load_id, "image_sha256": plan["cases"][case],
                    "original_dimensions": original, "preprocessed_dimensions": image.size,
                })
                print(f"{key}: {metrics['seconds']:.2f} s ({len(journal.trials)}/{len(plan['trials'])})")
        except Exception as exc:
            error = {"model_key": model_key, "load_id": load_id, "stage": stage,
                     "type": type(exc).__name__, "message": str(exc), "runtime": runtime}
            if isinstance(exc, torch.OutOfMemoryError):
                error.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(DEVICE),
                             peak_reserved_bytes=torch.cuda.max_memory_reserved(DEVICE))
            journal.commit("events", uuid4().hex, error)
            print(f"Stopped at {stage}: {exc}")
            return
        finally:
            del model, processor
            gc.collect()
            try:
                torch.cuda.empty_cache()
                allocated = torch.cuda.memory_allocated(DEVICE)
            except RuntimeError as exc:
                journal.commit("events", uuid4().hex, {"stage": "cleanup", "model_key": model_key,
                                                       "load_id": load_id, "message": str(exc)})
                raise
            journal.commit("events", uuid4().hex, {"stage": "cleanup", "model_key": model_key,
                                                   "load_id": load_id, "allocated_after_cleanup_bytes": allocated})
