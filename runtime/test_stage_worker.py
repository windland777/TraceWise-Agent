"""Exercise the staging and batching protocol without torch or GPU access."""

from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock

from stage_worker import MAX_BATCH, MAX_INPUT, Worker, trim_reply


class StageWorkerTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        self.model.generation_config.eos_token_id = [0, 9]
        self.tok = Mock(pad_token_id=0)
        self.tok.apply_chat_template.side_effect = lambda msgs, **kwargs: msgs[0]["content"]
        self.tok.side_effect = lambda prompt, **kwargs: {"input_ids": [1] * len(prompt)}
        self.tok.decode.side_effect = lambda tokens, **kwargs: "".join(
            str(t) for t in tokens if t not in (0, 9)
        )
        self.merge = Mock()
        tensor_lib = SimpleNamespace(
            inference_mode=nullcontext, cuda=SimpleNamespace(get_device_name=lambda: "test")
        )
        self.worker = Worker(self.model, self.tok, tensor_lib, self.merge)

    @staticmethod
    def chat(n):
        return [dict(role="user", content="a" * n)]

    def test_merge_once_in_order(self):
        for stage in ("base", "grpo-step15", "not-a-stage"):
            with self.assertRaises(ValueError):
                self.worker.handle({"stage": stage})
        self.merge.assert_not_called()
        for stage in ("sft-v9", "grpo-step15"):
            self.assertEqual(self.worker.handle({"stage": stage})["ready"], stage)
            self.merge.assert_called_with(self.model, stage)
            with self.assertRaises(ValueError):
                self.worker.handle({"stage": stage})
        with self.assertRaises(ValueError):
            self.worker.handle({"stage": "sft-v9"})
        self.assertEqual(self.merge.call_count, 2)

    def test_partial_merge_disables_worker(self):
        self.merge.side_effect = RuntimeError("incomplete checkpoint")
        with self.assertRaisesRegex(RuntimeError, "incomplete checkpoint"):
            self.worker.handle({"stage": "sft-v9"})
        with self.assertRaisesRegex(RuntimeError, "invalidated"):
            self.worker.handle(self.chat(1))
        self.model.generate.assert_not_called()

    def test_no_truncation_or_generation_on_overflow(self):
        huge = self.chat(MAX_INPUT + 1)
        self.assertEqual(self.worker.handle({"count_only": huge}), {"input_tokens": MAX_INPUT + 1})
        self.assertIn("error", self.worker.handle(huge))
        for malformed in ({}, None, {"batch": []}, {"batch": [huge] * (MAX_BATCH + 1)}):
            with self.assertRaises(ValueError):
                self.worker.handle(malformed)
        self.model.generate.assert_not_called()

    def test_mixed_lengths_eos_and_invalid_member(self):
        self.assertEqual(self.tok.padding_side, "left")
        inputs = MagicMock()
        inputs.input_ids.size.return_value = 4
        self.tok.pad.return_value.to.return_value = inputs
        generated = MagicMock()
        generated.__getitem__.return_value.tolist.return_value = [[1, 9, 0, 0], [2, 3, 4, 0]]
        self.model.generate.return_value = generated
        rows = self.worker.handle({"batch": [self.chat(2), [], self.chat(4)]})["results"]
        generated.__getitem__.assert_called_once_with((slice(None), slice(4, None)))
        self.assertEqual([rows[i]["text"] for i in (0, 2)], ["1", "234"])
        self.assertEqual([rows[i]["input_tokens"] for i in (0, 2)], [2, 4])
        self.assertEqual([rows[i]["output_tokens"] for i in (0, 2)], [2, 4])
        self.assertIn("error", rows[1])
        args = self.model.generate.call_args.kwargs
        self.assertFalse(args["do_sample"])
        self.assertEqual(args["max_new_tokens"], 480)
        self.assertEqual(trim_reply([1, 0, 0], 0), [1, 0])
        self.assertEqual(trim_reply([1, 2], 0), [1, 2])


if __name__ == "__main__":
    unittest.main()
