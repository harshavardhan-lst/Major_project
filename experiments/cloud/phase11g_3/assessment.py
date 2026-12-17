"""Experimental short questions and conservative text checks for each answer."""

from dataclasses import asdict

from src.bridge_inspection.vision.decomposed import ANSWER_INSTRUCTION, parse_answer
from src.bridge_inspection.vision.refined import _supports
from src.bridge_inspection.vision.structured import _OUT_OF_SCOPE

QUESTIONS = {
    "crack": "Is a visible fracture or crack present in the material?",
    "corrosion": "Is visible corrosion present on metallic material?",
    "spalling": "Is concrete surface material visibly missing or detached?",
    "exposed_reinforcement": "Is reinforcing steel visibly exposed through damaged concrete?",
}
ADEQUACY = "Is the photographed surface clear enough to assess visible damage?"
SANITY = "What is the main subject in this photo? Answer in a few words."
NARRATIVE = "Describe the visible condition of this bridge component. Identify visible damage and its location. Mention only what can be seen in the image."
DEFECTS = {"crack": "a surface fracture", "corrosion": "corrosion on metal", "spalling": "missing or detached concrete",
           "exposed_reinforcement": "exposed reinforcing steel"}


def assess(generate) -> dict:
    """Use independent image-and-question calls. Text checks cannot verify image content."""
    narrative = generate(NARRATIVE, 80)
    answers = {}
    for label, question in {**QUESTIONS, "view_adequacy": ADEQUACY}.items():
        prompt = f"{question} {ANSWER_INSTRUCTION}"
        generation = generate(prompt, 12)
        answers[label] = asdict(parse_answer(label, prompt, generation["raw_response"])) | {"generation": generation}

    findings, decisions = {}, {}
    adequate = answers["view_adequacy"]["answer"] == "yes"
    for label in QUESTIONS:
        answer = answers[label]["answer"]
        if answer == "yes":
            prompt = (f"What visible cue supports {DEFECTS[label]}? Name the bridge part and where on it in one short sentence. "
                      "If you cannot see the cue, say Uncertain.")
            generation = generate(prompt, 64)
            cue = generation["raw_response"].strip()
            valid = bool(not _OUT_OF_SCOPE.search(cue) and _supports(label, cue, None, None))
            findings[label] = {"evidence_text": cue if valid else None, "text_status": "accepted" if valid else "uncertain",
                               "generation": generation, "visual_review": "required"}
            decisions[label] = "yes" if valid else "uncertain"
        else:
            decisions[label] = "no" if adequate and answer == "no" else "uncertain"

    positive = [label for label, value in decisions.items() if value == "yes"]
    uncertain = [label for label, value in decisions.items() if value == "uncertain"]
    if positive:
        damage_types = positive
        status = "partial" if uncertain or not adequate else "complete"
    else:
        damage_types = ["uncertain"] if uncertain else ["no_visible_damage"]
        status = "uncertain" if uncertain else "complete"
    return {
        "damage_types": damage_types, "uncertain_damage_types": uncertain, "damage_decisions": decisions,
        "observation_status": status, "view_adequate": adequate, "answers": answers, "damage_specific_evidence": findings,
        "narrative": narrative | {"format_status": "nonempty" if narrative["raw_response"].strip() else "empty",
                                  "visual_review": "required"},
    }
