"""One local Transformers process for both SDK sessions. No network or chat memory."""

import json
import os
import sys
import time
from contextlib import redirect_stdout


def main():
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        DO_NOT_TRACK="1",
    )
    import torch

    from checkpoint_eval import init, merge

    stage = sys.argv[1]
    if stage not in {"base", "sft-v9", "grpo-step15"}:
        raise ValueError("unknown stage")
    started = time.monotonic()
    with redirect_stdout(sys.stderr):
        model, tok = init()
        if stage != "base":
            merge(model, "sft-v9")
        if stage == "grpo-step15":
            merge(model, stage)
    print(
        json.dumps(
            dict(
                ready=stage,
                load_seconds=round(time.monotonic() - started, 3),
                gpu=torch.cuda.get_device_name(),
            )
        ),
        flush=True,
    )
    for line in sys.stdin:
        request = json.loads(line)
        counting = isinstance(request, dict) and "count_only" in request
        messages = request["count_only"] if counting else request
        start = time.monotonic()
        prompt = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = tok(prompt, return_tensors="pt", add_special_tokens=False)
        n = inputs.input_ids.size(1)
        if counting:
            print(json.dumps({"input_tokens": n}), flush=True)
            continue
        if n > 4096:
            print(json.dumps({"error": "role context exceeds 4096 tokens"}), flush=True)
            continue
        inputs = inputs.to("cuda")
        with torch.inference_mode(), redirect_stdout(sys.stderr):
            result = model.generate(
                **inputs,
                max_new_tokens=480,
                do_sample=False,
                use_cache=True,
                pad_token_id=tok.pad_token_id,
            )
        reply = result[0, n:]
        print(
            json.dumps(
                dict(
                    text=tok.decode(reply, skip_special_tokens=True).strip(),
                    input_tokens=n,
                    output_tokens=len(reply),
                    seconds=round(time.monotonic() - start, 3),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
