import hashlib
import json
from pathlib import Path
import struct


SUPPORT = Path(__file__).parent / "plamo_support"
SUPPORT_HASHES = {
    "modeling_plamo.py": "498ff5f52b565315325ffff29b6c5e628a55156a4df5cd2bacb48a9c8697f32b",
    "tokenization_plamo.py": "68b769d516541603857ce9d2813e48193efe41abb64c1091311b973d491724d9",
    "tokenizer.jsonl": "bdce9e430e65931b28c56de2054f52b4cf8ed59b322db125e016d724d06dbb0e",
}
LAYER = "model.layers.layers."


def inspect_weights(path):
    try:
        with path.open("rb") as stream:
            length_bytes = stream.read(8)
            if len(length_bytes) != 8:
                raise ValueError("Safetensorsのヘッダーが不正です。")
            length = struct.unpack("<Q", length_bytes)[0]
            if length > 32 * 1024 * 1024 or length > path.stat().st_size - 8:
                raise ValueError("Safetensorsのヘッダー長が不正です。")
            header = json.loads(stream.read(length))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError("Safetensorsを読み取れません。") from error
    required = ["model.embed_tokens.weight", LAYER + "0.mixer.q_norm.weight", LAYER + "0.mixer.k_norm.weight"]
    if not isinstance(header, dict) or any(key not in header for key in required):
        raise ValueError("PLaMo 3のSafetensors重みではありません。")
    return header


def infer_config(header):
    def shape(name):
        return header[name]["shape"]
    def linear_rows(name):
        key = name + ".weight"
        if key not in header:
            key = name + ".weight_packed"
        return shape(key)[0]
    vocab, hidden = shape("model.embed_tokens.weight")
    head_dim = shape(LAYER + "0.mixer.q_norm.weight")[0]
    # The packed tensor's second dimension is halved; block scales retain K/16.
    output = LAYER + "0.mixer.o_proj"
    q_width = shape(output + ".weight")[1] if output + ".weight" in header else shape(output + ".weight_scale")[1] * 16
    q_heads = q_width // head_dim
    kv_heads = (linear_rows(LAYER + "0.mixer.qkv_proj") // head_dim - q_heads) // 2
    layers = {int(key[len(LAYER):].split(".", 1)[0]) for key in header if key.startswith(LAYER)}
    if layers != set(range(len(layers))):
        raise ValueError("モデルのレイヤーが欠落しています。")
    return dict(hidden_size=hidden, vocab_size=vocab, num_hidden_layers=len(layers), head_dim=head_dim,
                num_attention_heads=q_heads, num_key_value_heads=kv_heads,
                intermediate_size=linear_rows(LAYER + "0.mlp.gate_up_proj") // 2,
                tie_word_embeddings="lm_head.weight" not in header, scale_embedding=False,
                max_position_embeddings=262144, window_size=2048, sliding_window_pattern=8,
                rope_theta=1000000, rope_local_theta=10000, rope_scaling_factor=256.0,
                initial_context_length=4096, bos_token_id=1, eos_token_id=1, pad_token_id=3)


def dequantize_weight(packed, scale, global_scale):
    import torch
    import comfy_kitchen as kitchen
    from comfy_kitchen.float_utils import to_blocked
    # compressed-tensors packs the even element in the low nibble and stores
    # inverse global scales, unlike Kitchen's native blocked scale layout.
    return kitchen.dequantize_nvfp4(packed, global_scale.reciprocal(), to_blocked(scale, flatten=False), output_type=torch.float32, hi_first=False)


def load_model(path):
    import torch
    from safetensors import safe_open
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    from .translation import contained
    import folder_paths

    for name, digest in SUPPORT_HASHES.items():
        if hashlib.sha256((SUPPORT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"同梱の公式サポートファイルが不正です: {name}")
    weights = path / "model.safetensors" if path.is_dir() else path
    weights = contained(Path(folder_paths.models_dir) / "LLM", weights)
    header = inspect_weights(weights)
    options = infer_config(header)
    config_path = contained(Path(folder_paths.models_dir) / "LLM", weights.parent / "config.json")
    if config_path.is_file():
        config_data = json.loads(config_path.read_text(encoding="utf-8"))
        # Read only inference settings, never auto_map or checkpoint-owned code.
        for key in ("rms_norm_eps", "scale_embedding", "max_position_embeddings", "window_size", "sliding_window_pattern", "rope_theta", "rope_local_theta", "rope_scaling_factor", "initial_context_length"):
            if key in config_data:
                options[key] = config_data[key]
    model_class = get_class_from_dynamic_module("modeling_plamo.Plamo3ForCausalLM", str(SUPPORT), local_files_only=True)
    tokenizer_class = get_class_from_dynamic_module("tokenization_plamo.Plamo3Tokenizer", str(SUPPORT), local_files_only=True)
    tokenizer = tokenizer_class(vocab_file=str(SUPPORT / "tokenizer.jsonl"), bos_token="<|plamo:bos|>", eos_token="<|plamo:bos|>", additional_special_tokens=["<|plamo:tag|>"], break_around_consecutive_spaces_threshold=2, break_around_repeated_chars_threshold=4)
    config_class = model_class.config_class
    config = config_class(**options)
    with torch.device("meta"):
        model = model_class(config)
    # Assign one tensor at a time so large checkpoints do not need a second
    # complete state dict in memory. No tensors survive this load/translation.
    expected = set(model.state_dict())
    loaded = set()
    with safe_open(str(weights), framework="pt", device="cpu") as reader:
        for key in reader.keys():
            if key.endswith(".weight_packed"):
                prefix = key[:-len(".weight_packed")]
                value = dequantize_weight(reader.get_tensor(key), reader.get_tensor(prefix + ".weight_scale"), reader.get_tensor(prefix + ".weight_global_scale"))
                target = prefix + ".weight"
            elif key in expected:
                value = reader.get_tensor(key)
                if value.dtype not in (torch.float32, torch.float16, torch.bfloat16):
                    raise ValueError(f"未対応の重みdtypeです: {key} ({value.dtype})")
                value = value.to(torch.float32)
                target = key
            elif key.endswith((".weight_scale", ".weight_global_scale", ".input_global_scale")):
                continue
            else:
                raise ValueError(f"未対応の重みです: {key}")
            model.load_state_dict({target: value}, strict=False, assign=True)
            loaded.add(target)
    if config.tie_word_embeddings:
        model.tie_weights()
        loaded.add("lm_head.weight")
    if expected - loaded:
        raise ValueError(f"モデルの重みが不足しています: {sorted(expected - loaded)[:3]}")
    return model.eval(), tokenizer
