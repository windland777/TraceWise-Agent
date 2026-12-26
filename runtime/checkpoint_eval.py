import json

from tw_paths import WEIGHTS as ROOT


def init():
    import torch
    from accelerate import init_empty_weights
    from safetensors import safe_open
    from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForCausalLM

    base = ROOT / "base"
    config = AutoConfig.from_pretrained(base, local_files_only=True).text_config
    config._attn_implementation = "sdpa"
    free, _ = torch.cuda.mem_get_info()
    if free < 19 * 1024**3:
        raise RuntimeError(
            f"需要约 19 GiB 空闲显存，当前仅有 {free / 1024**3:.2f} GiB。请先退出本地 1.7B 推理服务。"
        )
    # Allocate parameters once. The multimodal checkpoint also contains a vision
    # tower and auxiliary tensors which are never loaded into the text model.
    with init_empty_weights():
        model = Qwen3_5ForCausalLM(config)
    expected = model.state_dict()
    files = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    by_file = {}
    for name in expected:
        source = (
            name.replace("model.", "model.language_model.", 1)
            if name.startswith("model.")
            else name
        )
        by_file.setdefault(files[source], []).append((name, source))
    state = {}
    for file, names in by_file.items():
        print("loading", file, len(names), flush=True)
        with safe_open(base / file, framework="pt", device="cpu") as reader:
            for name, source in names:
                value = reader.get_tensor(source)
                if value.shape != expected[name].shape or value.dtype not in [
                    torch.float32,
                    torch.bfloat16,
                    torch.float16,
                ]:
                    raise ValueError(name)
                state[name] = value.to("cuda", dtype=torch.bfloat16)
        del value
    model.load_state_dict(state, strict=True, assign=True)
    model.eval().requires_grad_(False).to("cuda")
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    print(
        "strict text load",
        len(state),
        sum(t.numel() for t in state.values()),
        flush=True,
    )
    return model, tokenizer


def merge(model, stage):
    """Require all LoRA targets and tensors to match before applying an update."""
    import torch
    from safetensors.torch import load_file

    folder = ROOT / "adapters" / stage
    cfg = json.loads((folder / "adapter_config.json").read_text())
    if (
        cfg["peft_type"] != "LORA"
        or cfg.get("use_dora")
        or cfg.get("use_rslora")
        or cfg.get("fan_in_fan_out")
        or cfg.get("bias") != "none"
        or cfg.get("rank_pattern")
        or cfg.get("alpha_pattern")
        or cfg.get("modules_to_save")
    ):
        raise ValueError("Unexpected adapter configuration")
    tensors = load_file(folder / "adapter_model.safetensors", device="cpu")
    targets = {k: v for k, v in model.named_modules() if k.split(".")[-1] in cfg["target_modules"]}
    prefix = "base_model.model."
    keys = {
        prefix + name + ".lora_" + suffix + ".weight" for name in targets for suffix in ("A", "B")
    }
    if set(tensors) != keys or not targets:
        raise ValueError(f"Unmatched LoRA matrices: {len(set(tensors) ^ keys)}")
    r = cfg["r"]
    scale = cfg["lora_alpha"] / r
    with torch.no_grad():
        for name, layer in targets.items():
            a = tensors[prefix + name + ".lora_A.weight"]
            b = tensors[prefix + name + ".lora_B.weight"]
            if (r, layer.in_features) != a.shape or (layer.out_features, r) != b.shape:
                raise ValueError(name)
            update = (b.to("cuda", torch.float32) @ a.to("cuda", torch.float32)) * scale
            if not torch.isfinite(update).all():
                raise ValueError(f"Nonfinite adapter {stage}")
            layer.weight.add_(update.to(layer.weight.dtype))
            del update
    print("merged", stage, len(targets), flush=True)
    return len(targets)
