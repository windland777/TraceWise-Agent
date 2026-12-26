"""Offline CPU BGE worker. The parent supplies the query instruction, if needed."""

import json
import os
import sys
from contextlib import redirect_stdout

from tw_paths import WEIGHTS as MODELS

WEIGHTS = MODELS / "bge-small-zh-v1.5"


def main():
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        DO_NOT_TRACK="1",
        TOKENIZERS_PARALLELISM="false",
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
    )
    # Keep dependency diagnostics out of the JSONL protocol, including during imports.
    output = sys.stdout
    with redirect_stdout(sys.stderr):
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(4)
        tokenizer = AutoTokenizer.from_pretrained(WEIGHTS, local_files_only=True)
        model = AutoModel.from_pretrained(WEIGHTS, local_files_only=True).cpu().eval()
        if model.config.hidden_size != 512:
            raise ValueError("Expected 512-dimensional BGE weights")
        print(json.dumps({"ready": WEIGHTS.name}), file=output, flush=True)

        for line in sys.stdin:
            texts = json.loads(line)
            if (
                not isinstance(texts, list)
                or not 1 <= len(texts) <= 64
                or not all(isinstance(text, str) for text in texts)
            ):
                raise ValueError("Expected a JSON array of 1 to 64 strings")
            vectors = []
            with torch.inference_mode():
                for start in range(0, len(texts), 8):
                    inputs = tokenizer(
                        texts[start : start + 8],
                        padding=True,
                        truncation=True,
                        max_length=512,
                        return_tensors="pt",
                    )
                    cls = model(**inputs).last_hidden_state[:, 0]
                    vectors.extend(torch.nn.functional.normalize(cls, p=2, dim=1).tolist())
            print(json.dumps(vectors, allow_nan=False), file=output, flush=True)


if __name__ == "__main__":
    main()
