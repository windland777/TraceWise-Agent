"""WSL inference worker. Only model parameters are shared across SDK sessions."""

import json
import os
import sys
import time
from contextlib import redirect_stdout

STAGES = ("base", "sft-v9", "grpo-step15")
MAX_INPUT = 4096
MAX_BATCH = 8


def trim_reply(tokens, eos):
    """Keep the stopping token (as in dual_model.py), discard padding after it."""
    stops = eos if isinstance(eos, (list, tuple)) else (eos,)
    for index, token in enumerate(tokens):
        if token in stops:
            return tokens[: index + 1]
    return tokens


class Worker:
    def __init__(self, model, tokenizer, torch, merge):
        self.model, self.tok = model, tokenizer
        self.torch, self.merge = torch, merge
        self.stage = "base"
        self.tok.padding_side = "left"

    def advance(self, stage):
        if STAGES[STAGES.index(self.stage) + 1 :][:1] != (stage,):
            raise ValueError("expected the next checkpoint in sequence")
        # A failed in-place merge may leave a partially updated model. Never reuse it.
        self.stage = None
        self.merge(self.model, stage)
        self.stage = stage

    def encode(self, messages):
        if not isinstance(messages, list) or not messages:
            raise ValueError("expected a non-empty conversation")
        prompt = self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return self.tok(prompt, add_special_tokens=False)["input_ids"]

    def generate(self, rows):
        started = time.monotonic()
        inputs = self.tok.pad(
            [{"input_ids": ids, "attention_mask": [1] * len(ids)} for ids in rows],
            padding=True,
            return_tensors="pt",
        ).to("cuda")
        width = inputs.input_ids.size(1)
        if width != max(map(len, rows)) or width > MAX_INPUT:
            raise ValueError("unexpected padded prompt width")
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=480,
                do_sample=False,
                use_cache=True,
                pad_token_id=self.tok.pad_token_id,
            )
        generated = output[:, width:].tolist()
        seconds = round(time.monotonic() - started, 3)
        answers = []
        for ids, tokens in zip(rows, generated, strict=True):
            reply = trim_reply(tokens, self.model.generation_config.eos_token_id)
            answers.append(
                dict(
                    text=self.tok.decode(reply, skip_special_tokens=True),
                    input_tokens=len(ids),
                    output_tokens=len(reply),
                    seconds=seconds,
                    batch_size=len(rows),
                )
            )
        return answers

    def batch(self, chats):
        if not isinstance(chats, list) or not 1 <= len(chats) <= MAX_BATCH:
            raise ValueError("expected 1 to 8 chats")
        results, valid = [None] * len(chats), {}
        for i, chat in enumerate(chats):
            try:
                ids = self.encode(chat)
                if len(ids) > MAX_INPUT:
                    raise ValueError("role context exceeds 4096 tokens")
                valid[i] = ids
            except Exception as exc:
                results[i] = {"error": str(exc)[:240]}
        if valid:
            answers = self.generate(list(valid.values()))
            for i, answer in zip(valid, answers, strict=True):
                results[i] = answer
        return results

    def ready(self, start):
        return dict(
            ready=self.stage,
            load_seconds=round(time.monotonic() - start, 3),
            gpu=self.torch.cuda.get_device_name(),
        )

    def handle(self, request):
        if self.stage is None:
            raise RuntimeError("worker invalidated by failed merge")
        if isinstance(request, list):
            return self.batch([request])[0]
        if not isinstance(request, dict) or len(request) != 1:
            raise ValueError("invalid worker request")
        if "count_only" in request:
            return {"input_tokens": len(self.encode(request["count_only"]))}
        if "batch" in request:
            return {"results": self.batch(request["batch"])}
        if "stage" in request:
            start = time.monotonic()
            self.advance(request["stage"])
            return self.ready(start)
        raise ValueError("unknown worker operation")


def main():
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        DO_NOT_TRACK="1",
    )
    import torch

    from checkpoint_eval import init, merge

    stage = sys.argv[1] if len(sys.argv) > 1 else "base"
    index = STAGES.index(stage)
    start = time.monotonic()
    with redirect_stdout(sys.stderr):
        worker = Worker(*init(), torch, merge)
        for target in STAGES[1 : index + 1]:
            worker.advance(target)
    print(json.dumps(worker.ready(start)), flush=True)
    for line in sys.stdin:
        try:
            with redirect_stdout(sys.stderr):
                response = worker.handle(json.loads(line))
        except Exception as exc:
            response = {"error": f"{type(exc).__name__}: {exc}"[:240]}
        print(json.dumps(response), flush=True)
        if worker.stage is None:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
