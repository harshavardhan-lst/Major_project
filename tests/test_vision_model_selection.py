from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import unittest
from unittest.mock import patch

from src.bridge_inspection.vision import inference
from src.bridge_inspection.vision.__main__ import main


class ModelSelectionTests(unittest.TestCase):
    def test_default_loader_and_explicit_500m_resolve_distinct_checkpoints(self):
        with (
            patch.object(inference, "snapshot_download", return_value="cached") as download,
            patch.object(inference.AutoProcessor, "from_pretrained"),
            patch.object(inference.AutoModelForMultimodalLM, "from_pretrained") as from_pretrained,
        ):
            inference.load_model()
            self.assertEqual(download.call_args.args, ("HuggingFaceTB/SmolVLM-256M-Instruct",))
            self.assertEqual(download.call_args.kwargs["revision"], "d039ab0d4b9311b617e8ffec1d06c8464364aeb3")
            inference.load_model("500m")
            self.assertEqual(download.call_args.args, ("HuggingFaceTB/SmolVLM-500M-Instruct",))
            self.assertEqual(download.call_args.kwargs["revision"], "753c1752602b5e739af7a7fa6947a635051897a3")
            for call in from_pretrained.call_args_list:
                self.assertEqual(call.kwargs["device_map"], {"": "cpu"})
                self.assertIs(call.kwargs["dtype"], inference.torch.float32)

    def test_check_model_cli_forwards_default_and_explicit_selection(self):
        for flags, expected in (([], "256m"), (["--model", "500M"], "500m")):
            with (
                self.subTest(flags=flags),
                patch("sys.argv", ["vision", "--check-model", *flags]),
                patch.object(inference, "load_model", side_effect=RuntimeError("simulated failure")) as load,
                redirect_stdout(StringIO()),
                redirect_stderr(StringIO()),
            ):
                self.assertEqual(main(), 1)
                load.assert_called_once_with(expected)

    def test_cli_rejects_unknown_model_without_loading(self):
        with (
            patch("sys.argv", ["vision", "--check-model", "--model", "unknown"]),
            patch.object(inference, "load_model") as load,
            redirect_stderr(StringIO()),
            self.assertRaises(SystemExit) as error,
        ):
            main()
        self.assertEqual(error.exception.code, 2)
        load.assert_not_called()
