"""Focused damage questions and conservative aggregation of their answers."""

from dataclasses import dataclass
import re
from typing import Literal

QUESTIONS = (
    ("crack", "Is a crack visible in the bridge surface?"),
    ("corrosion", "Is rust or corrosion visible on metal?"),
    ("spalling", "Is surface concrete visibly chipped away (spalling)?"),
    ("exposed_reinforcement", "Are any reinforcing bars visibly exposed?"),
)
ANSWER_INSTRUCTION = "Answer only Yes, No, or Uncertain."
Answer = Literal["yes", "no", "uncertain"]
_ANSWER = re.compile(r"(?:answer\s*:\s*)?(yes|no|uncertain)[.!]?", re.I)


@dataclass(frozen=True)
class QuestionAnswer:
    damage_type: str
    question: str
    answer: Answer
    response_status: str
    raw_model_response: str


@dataclass(frozen=True)
class DecomposedObservation:
    damage_types: tuple[str, ...]
    uncertain_damage_types: tuple[str, ...]
    response_status: str
    questions: tuple[QuestionAnswer, ...]


def parse_answer(damage_type: str, question: str, raw: str) -> QuestionAnswer:
    match = _ANSWER.fullmatch(raw.strip())
    if match is None:
        return QuestionAnswer(damage_type, question, "uncertain", "fallback", raw)
    return QuestionAnswer(damage_type, question, match[1].lower(), "parsed", raw)


def summarize_answers(answers: tuple[QuestionAnswer, ...]) -> DecomposedObservation:
    labels = [answer.damage_type for answer in answers]
    expected = {damage_type for damage_type, _ in QUESTIONS}
    if len(labels) != len(expected) or set(labels) != expected:
        raise ValueError("Expected exactly one answer for each damage question.")

    positive = tuple(item.damage_type for item in answers if item.answer == "yes")
    uncertain = tuple(item.damage_type for item in answers if item.answer == "uncertain")
    if uncertain:
        if positive:
            return DecomposedObservation(positive, uncertain, "partial", answers)
        return DecomposedObservation(("uncertain",), uncertain, "uncertain", answers)
    return DecomposedObservation(positive or ("no_visible_damage",), (), "complete", answers)
