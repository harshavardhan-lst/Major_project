"""Validated single-image observations over a replaceable generation backend."""

from dataclasses import dataclass
from typing import Literal, Protocol

from PIL import Image

from ..timing import measure
from .models import ModelSpec
from . import refined
from .structured import StructuredObservation, parse_observation

RunKind = Literal["model", "synthetic"]
MAX_OBSERVATION_TOKENS = 150
# Preserve the Phase 5.8 wording while keeping the application independent of the experiment runner.
REFINED_PROMPT = """Describe only what you can see. Do not give measurements, hidden defects, safety or repair claims.
Return exactly five short lines. Use these damage labels: crack, corrosion, spalling, exposed_reinforcement, no_visible_damage, uncertain.
List confirmed visible damage labels separated by commas. Check that every defect named in Evidence is listed in Damage, and that every listed defect has visible evidence. Use no_visible_damage alone for a clear intact view. Use uncertain alone for an unclear view and explain why.
Component: ...
Damage: ...
Location: ...
Evidence: ...
Uncertainty: ...
Use none for inapplicable fields."""
CORRECTION = (
    "The previous answer failed the response checks. Inspect the image again. "
    "Return only the five fields above. Match every definite damage claim in Evidence to a label in Damage. "
    "If the visible evidence is insufficient for a consistent answer, use uncertain and explain what limits the view."
)
APPROVED_PROMPTS = {
    "initial": REFINED_PROMPT, "corrective": f"{REFINED_PROMPT}\n\n{CORRECTION}",
    **refined.PROMPTS,
}


class VisionBackendError(RuntimeError):
    """Generation failed before a usable response was returned."""


class VisionBackend(Protocol):
    model_spec: ModelSpec
    run_kind: RunKind

    def generate(self, image: Image.Image, prompt: str, *, max_new_tokens: int) -> str:
        """Return the generated response text, or raise VisionBackendError."""


@dataclass(frozen=True)
class ObservationAttempt:
    prompt_variant: str
    raw_response: str | None
    status: str
    validation_reason: str | None


@dataclass(frozen=True)
class VisionResult:
    observation: StructuredObservation
    attempts: tuple[ObservationAttempt, ...]


def observe_image(backend: VisionBackend, image: Image.Image) -> VisionResult:
    attempts = []
    use_refined = getattr(backend, "observation_contract", None) == refined.CONTRACT
    variant = refined.INITIAL_VARIANT if use_refined else "initial"
    for _ in range(2):
        name = {"initial": "phase5_8_refined", "corrective": "phase5_8_refined_corrective"}.get(variant, variant)
        try:
            with measure("vision_execution"):
                raw = backend.generate(image, APPROVED_PROMPTS[variant], max_new_tokens=MAX_OBSERVATION_TOKENS)
        except VisionBackendError:
            reason = "The vision backend failed to return an observation. Check the backend and retry the inspection."
            attempts.append(ObservationAttempt(name, None, "backend_error", reason))
            observation = StructuredObservation(None, ("uncertain",), None, None, reason, "", "backend_error")
            break
        correction_kind = "fields"
        if isinstance(raw, str):
            with measure("semantic_validation"):
                if use_refined:
                    observation, correction_kind = refined.validate(raw)
                else:
                    observation = parse_observation(raw)
        else:
            reason = "The backend returned a response that was not text."
            observation = StructuredObservation(None, ("uncertain",), None, None, reason, "", "fallback")
            raw = None
        reason = observation.uncertainty_reason if not use_refined or observation.response_status == "fallback" else None
        attempts.append(ObservationAttempt(name, raw, observation.response_status, reason))
        if observation.response_status != "fallback":
            break
        variant = f"{refined.CONTRACT}_fix_{correction_kind}" if use_refined else "corrective"
    return VisionResult(observation, tuple(attempts))
