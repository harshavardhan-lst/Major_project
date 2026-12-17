from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from src.bridge_inspection.vision.__main__ import main
from src.bridge_inspection.vision.decomposed import (
    ANSWER_INSTRUCTION, QUESTIONS, parse_answer, summarize_answers,
)


def result_for(*responses):
    return summarize_answers(tuple(
        parse_answer(label, question, raw) for (label, question), raw in zip(QUESTIONS, responses)
    ))


class DecomposedParsingTests(unittest.TestCase):
    def test_accepts_only_single_answers_and_retains_raw_text(self):
        for raw, expected in ((" Yes.\n", "yes"), ("Answer: NO!", "no"), ("Uncertain", "uncertain")):
            with self.subTest(raw=raw):
                answer = parse_answer("crack", QUESTIONS[0][1], raw)
                self.assertEqual(answer.answer, expected)
                self.assertEqual(answer.response_status, "parsed")
                self.assertEqual(answer.raw_model_response, raw)

    def test_ambiguous_contradictory_and_malformed_answers_abstain(self):
        for raw in ("", "Answer: wood.", "Yes and no", "Yes.\nNo.", "Yes?", "Maybe",
                    "Yes, there might be a crack.", "Yes / No / Uncertain"):
            with self.subTest(raw=raw):
                answer = parse_answer("crack", QUESTIONS[0][1], raw)
                self.assertEqual((answer.answer, answer.response_status), ("uncertain", "fallback"))
                self.assertEqual(answer.raw_model_response, raw)

    def test_multiple_positive_labels(self):
        result = result_for("yes", "no", "yes", "no")
        self.assertEqual(result.damage_types, ("crack", "spalling"))
        self.assertEqual(result.uncertain_damage_types, ())
        self.assertEqual(result.response_status, "complete")

    def test_only_four_negative_answers_yield_no_visible_damage(self):
        self.assertEqual(result_for("no", "no", "no", "no").damage_types, ("no_visible_damage",))
        result = result_for("no", "no", "uncertain", "No. Yes.")
        self.assertEqual(result.damage_types, ("uncertain",))
        self.assertEqual(result.response_status, "uncertain")
        self.assertEqual(result.uncertain_damage_types, ("spalling", "exposed_reinforcement"))

    def test_positives_are_retained_when_another_question_is_uncertain(self):
        result = result_for("no", "uncertain", "yes", "no")
        self.assertEqual(result.damage_types, ("spalling",))
        self.assertEqual(result.uncertain_damage_types, ("corrosion",))
        self.assertEqual(result.response_status, "partial")

    def test_missing_and_duplicate_questions_are_rejected(self):
        answers = result_for("yes", "no", "no", "no").questions
        with self.assertRaisesRegex(ValueError, "exactly one"):
            summarize_answers(answers[:-1])
        with self.assertRaisesRegex(ValueError, "exactly one"):
            summarize_answers(answers[:-1] + answers[:1])


class DecomposedInferenceTests(unittest.TestCase):
    def test_cli_loads_one_cached_model_for_four_independent_questions(self):
        from src.bridge_inspection.vision import inference

        image = Image.new("RGB", (20, 10))
        processor, model = Mock(), Mock()
        processor.return_value.to.return_value = {"input_ids": inference.torch.tensor([[1, 2]])}
        processor.decode.side_effect = ["No.", "uncertain", "Answer: Yes", "No"]
        model.generate.return_value = inference.torch.tensor([[1, 2, 42]])
        stdout, stderr = StringIO(), StringIO()
        with (
            patch("sys.argv", ["vision", "--decomposed", "fixture.jpg"]),
            patch("src.bridge_inspection.vision.__main__.load_image", return_value=(image, image.size)),
            patch.object(inference, "load_model", return_value=(processor, model)) as loader,
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            self.assertEqual(main(), 0)
        loader.assert_called_once_with("256m", local_files_only=True)
        self.assertEqual(len(processor.apply_chat_template.call_args_list), 4)
        self.assertEqual(model.generate.call_count, 4)
        for (_, question), template_call, processor_call, generate_call, decode_call in zip(
            QUESTIONS, processor.apply_chat_template.call_args_list, processor.call_args_list,
            model.generate.call_args_list, processor.decode.call_args_list, strict=True,
        ):
            self.assertEqual(template_call.args[0], [{
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": f"{question} {ANSWER_INSTRUCTION}"}],
            }])
            self.assertEqual(processor_call.kwargs["images"], [image])
            self.assertEqual(generate_call.kwargs["max_new_tokens"], 12)
            self.assertFalse(generate_call.kwargs["do_sample"])
            self.assertEqual(generate_call.kwargs["num_beams"], 1)
            self.assertEqual(decode_call.args[0].tolist(), [42])
            self.assertEqual(decode_call.kwargs, {"skip_special_tokens": True})
        result = json.loads(stdout.getvalue())
        self.assertEqual(result["damage_types"], ["spalling"])
        self.assertEqual(result["uncertain_damage_types"], ["corrosion"])
        self.assertIn("Inference time:", stderr.getvalue())

    def test_invalid_cli_combinations_fail_before_loading_image(self):
        for flags in (("--decomposed", "--model", "500m", "fixture.jpg"),
                      ("--decomposed", "--structured", "fixture.jpg"),
                      ("--decomposed", "--check-model")):
            with (
                self.subTest(flags=flags),
                patch("sys.argv", ["vision", *flags]),
                patch("src.bridge_inspection.vision.__main__.load_image") as load_image,
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit) as stopped,
            ):
                main()
            self.assertEqual(stopped.exception.code, 2)
            load_image.assert_not_called()

    def test_cached_processor_matches_one_turn_template_and_tokenized_inputs(self):
        from src.bridge_inspection.vision import inference

        spec = inference.MODEL_SPECS["256m"]
        cache = inference.MODEL_CACHE / f"models--{spec.repo_id.replace('/', '--')}" / "snapshots" / spec.revision
        if not (cache / "chat_template.json").is_file():
            self.skipTest("Pinned processor assets are not cached locally.")
        processor = inference.AutoProcessor.from_pretrained(
            cache, backend="pil", trust_remote_code=False, local_files_only=True
        )
        image = Image.new("RGB", (80, 60))
        for prompt in (inference.INSPECTION_PROMPT, inference.STRUCTURED_PROMPT,
                       f"{QUESTIONS[0][1]} {ANSWER_INSTRUCTION}"):
            with self.subTest(prompt=prompt):
                messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
                template_text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
                self.assertEqual(template_text, f"<|im_start|>User:<image>{prompt}<end_of_utterance>\nAssistant:")
                current = inference.prepare_inputs(processor, image, prompt=prompt)
                official_style = processor.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
                    processor_kwargs={"images": [image], "size": {"longest_edge": inference.MAX_IMAGE_EDGE}},
                )
                for field in ("input_ids", "attention_mask", "pixel_values", "pixel_attention_mask"):
                    self.assertTrue(inference.torch.equal(current[field], official_style[field]), field)
                self.assertGreater((current["input_ids"] == processor.image_token_id).sum().item(), 0)
        config = json.loads((Path(cache) / "generation_config.json").read_text(encoding="utf-8"))
        self.assertEqual(config["eos_token_id"], processor.tokenizer.convert_tokens_to_ids("<end_of_utterance>"))

    def test_standalone_worker_records_decomposed_raw_and_structured_results(self):
        from experiments import run_phase5_2_pilot as pilot
        from src.bridge_inspection.vision import images, inference

        image = Image.new("RGB", (20, 10))
        model = SimpleNamespace(device=SimpleNamespace(type="cpu"), dtype=inference.torch.float32, training=False)
        stdout = StringIO()
        with (
            patch("sys.argv", ["pilot-worker", "fixture.jpg", "decomposed"]),
            patch.object(images, "load_image", return_value=(image, image.size)),
            patch.object(inference, "load_model", return_value=(Mock(), model)) as loader,
            patch.object(inference, "_generate_response", side_effect=["no", "no", "yes", "uncertain"]) as generate,
            patch.object(pilot.psutil, "Process") as process,
            redirect_stdout(stdout),
        ):
            process.return_value.memory_info.return_value.peak_wset = 123
            exec(compile(pilot.WORKER, "<mocked-pilot-worker>", "exec"), {})
        loader.assert_called_once_with("256m", local_files_only=True)
        self.assertEqual(generate.call_count, 4)
        record = json.loads(stdout.getvalue().removeprefix(pilot.RESULT_PREFIX))
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["peak_process_working_set_bytes"], 123)
        self.assertEqual(record["raw_model_responses"]["spalling"], "yes")
        self.assertEqual(record["structured_result"]["damage_types"], ["spalling"])
        self.assertEqual(record["structured_result"]["uncertain_damage_types"], ["exposed_reinforcement"])
