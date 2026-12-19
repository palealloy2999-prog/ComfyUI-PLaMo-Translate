import hashlib
import json
from pathlib import Path, PureWindowsPath
import struct


SUPPORT = Path(__file__).parents[2] / "plamo_support"
SUPPORT_HASHES = {
    "modeling_plamo.py": "498ff5f52b565315325ffff29b6c5e628a55156a4df5cd2bacb48a9c8697f32b",
    "tokenization_plamo.py": "68b769d516541603857ce9d2813e48193efe41abb64c1091311b973d491724d9",
    "tokenizer.jsonl": "bdce9e430e65931b28c56de2054f52b4cf8ed59b322db125e016d724d06dbb0e",
}
LAYER = "model.layers.layers."


def read_header(path):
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
    if not isinstance(header, dict):
        raise ValueError("Safetensorsのヘッダーが不正です。")
    return header


def validate_header(header):
    required = ["model.embed_tokens.weight", LAYER + "0.mixer.q_norm.weight", LAYER + "0.mixer.k_norm.weight"]
    if any(key not in header for key in required):
        raise ValueError("PLaMo 3のSafetensors重みではありません。")
    for name in ("mixer.o_proj", "mixer.qkv_proj", "mlp.gate_up_proj"):
        prefix = LAYER + "0." + name
        if prefix + ".weight" not in header and prefix + ".weight_packed" not in header:
            raise ValueError(f"PLaMo 3の重みが不足しています: {prefix}")
        if prefix + ".weight_packed" in header:
            if any(prefix + suffix not in header for suffix in (".weight_scale", ".weight_global_scale")):
                raise ValueError(f"NVFP4の量子化情報が不足しています: {prefix}")
    return header


def inspect_weights(path):
    return validate_header(read_header(path))


def checkpoint_files(path, root):
    from ..translation import contained
    if path.is_file():
        return [contained(root, path)]
    index = contained(root, path / "model.safetensors.index.json")
    if not index.is_file():
        return [contained(root, path / "model.safetensors")]
    data = json.loads(index.read_text(encoding="utf-8"))
    mapping = data.get("weight_map") if isinstance(data, dict) else None
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Safetensorsのindexが不正です。")
    files = []
    if any(not isinstance(name, str) for name in mapping.values()):
        raise ValueError("Safetensorsのindexに不正なファイル名があります。")
    for name in sorted(set(mapping.values())):
        # Index entries have the same restricted path authority as combo inputs.
        if PureWindowsPath(name).drive or PureWindowsPath(name).root or Path(name).is_absolute():
            raise ValueError("Safetensorsのindexに絶対パスは指定できません。")
        file = contained(root, path / name)
        if file.suffix.lower() != ".safetensors":
            raise ValueError("Safetensorsのindexが別形式を参照しています。")
        files.append(file)
    return files


def inspect_checkpoint(path, root):
    header = {}
    for file in checkpoint_files(path, root):
        for key, value in read_header(file).items():
            if key == "__metadata__":
                continue
            if key in header:
                raise ValueError(f"分割モデルの重みが重複しています: {key}")
            header[key] = value
    return validate_header(header)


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


def load_nvfp4_linear(reader, prefix, linear_type, device):
    import torch
    from comfy_kitchen.float_utils import to_blocked

    packed = reader.get_tensor(prefix + ".weight_packed")
    scale = reader.get_tensor(prefix + ".weight_global_scale")
    if not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("NVFP4のglobal_scaleは正の有限値が必要です。")
    rows, packed_cols = packed.shape
    linear = linear_type(packed_cols * 2, rows, bias=False, device=device)
    state = {
        "weight": ((packed & 15) << 4) | (packed >> 4),
        "weight_scale": to_blocked(reader.get_tensor(prefix + ".weight_scale"), flatten=False),
        "weight_scale_2": scale.reciprocal(),
        "comfy_quant": torch.tensor(list(b'{"format":"nvfp4"}'), dtype=torch.uint8),
    }
    input_scale_key = prefix + ".input_global_scale"
    if input_scale_key in reader.keys():
        input_scale = reader.get_tensor(input_scale_key)
        if not torch.isfinite(input_scale).all() or (input_scale <= 0).any():
            raise ValueError("NVFP4のinput_global_scaleは正の有限値が必要です。")
        state["input_scale"] = input_scale.reciprocal()
    linear.load_state_dict(state, strict=True)
    return linear


def load_model(path, device=None):
    import torch
    from safetensors import safe_open
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    from ..translation import contained
    from .tokenizer import PLaMoTokenizer
    import folder_paths

    for name, digest in SUPPORT_HASHES.items():
        if hashlib.sha256((SUPPORT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"同梱の公式サポートファイルが不正です: {name}")
    root = Path(folder_paths.models_dir) / "LLM"
    files = checkpoint_files(path, root)
    header = inspect_checkpoint(path, root)
    options = infer_config(header)
    native_nvfp4 = any(key.endswith(".weight_packed") for key in header)
    dtype = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}.get(header["model.embed_tokens.weight"].get("dtype"))
    if dtype is None:
        raise ValueError("埋め込み重みのdtypeに対応していません。")
    linear_type = None
    if native_nvfp4:
        if device is None or device.type == "cpu":
            raise RuntimeError("NVFP4のCPU実行には対応していません。展開せずに実行するには対応GPUを選択してください。CPUではGGUFを使用できます。")
        from comfy import model_management
        from .inference_ops import nvfp4_linear_type
        if not model_management.supports_nvfp4_compute(device):
            raise RuntimeError("NVFP4のGPU演算に対応していません。対応GPU・Comfy Kitchenを確認してください。非量子化形式へ自動変換はしません。")
        linear_type = nvfp4_linear_type(dtype, device)
    if device is not None and device.type != "cpu":
        from comfy import model_management
        storage_bytes = sum(entry["data_offsets"][1] - entry["data_offsets"][0] for entry in header.values())
        model_management.free_memory(storage_bytes + 1024 ** 3, device)
    config_path = contained(root, (path if path.is_dir() else path.parent) / "config.json")
    if config_path.is_file():
        config_data = json.loads(config_path.read_text(encoding="utf-8"))
        # Read only inference settings, never auto_map or checkpoint-owned code.
        for key in ("rms_norm_eps", "scale_embedding", "max_position_embeddings", "window_size", "sliding_window_pattern", "rope_theta", "rope_local_theta", "rope_scaling_factor", "initial_context_length"):
            if key in config_data:
                options[key] = config_data[key]
    model_class = get_class_from_dynamic_module("modeling_plamo.Plamo3ForCausalLM", str(SUPPORT), local_files_only=True)
    tokenizer = PLaMoTokenizer(SUPPORT / "tokenizer.jsonl")
    config_class = model_class.config_class
    config = config_class(**options)
    with torch.device("meta"):
        model = model_class(config)
    if native_nvfp4:
        from .inference_ops import PLaMoRMSNorm, attention_type
        attention = attention_type(type(model.model.layers.layers[0].mixer))
        with torch.device("meta"):
            for i, layer in enumerate(model.model.layers.layers):
                layer.mixer = attention(config, i)
        norm_type = type(model.model.norm)
        for name, module in list(model.named_modules()):
            if isinstance(module, norm_type):
                model.set_submodule(name, PLaMoRMSNorm(module))
    # Assign one tensor at a time so large checkpoints do not need a second
    # complete state dict in memory. No tensors survive this load/translation.
    expected = set(model.state_dict())
    loaded = set()
    for weights in files:
        with safe_open(str(weights), framework="pt", device="cpu") as reader:
            for key in reader.keys():
                if key.endswith(".weight_packed"):
                    prefix = key[:-len(".weight_packed")]
                    target = prefix + ".weight"
                    if target not in expected:
                        raise ValueError(f"未対応の重みです: {target}")
                    model.set_submodule(prefix, load_nvfp4_linear(reader, prefix, linear_type, device))
                    loaded.add(target)
                    continue
                elif key in expected:
                    value = reader.get_tensor(key)
                    if value.dtype not in (torch.float32, torch.float16, torch.bfloat16):
                        raise ValueError(f"未対応の重みdtypeです: {key} ({value.dtype})")
                    value = value.to(device=device)
                    target = key
                elif key.endswith((".weight_scale", ".weight_global_scale", ".input_global_scale")):
                    continue
                else:
                    raise ValueError(f"未対応の重みです: {key}")
                parent, name = target.rsplit(".", 1)
                model.get_submodule(parent).load_state_dict({name: value}, strict=False, assign=True)
                loaded.add(target)
    if config.tie_word_embeddings:
        model.tie_weights()
        loaded.add("lm_head.weight")
    if expected - loaded:
        raise ValueError(f"モデルの重みが不足しています: {sorted(expected - loaded)[:3]}")
    model.plamo_native_decode = native_nvfp4 and device is not None and device.type == "cuda"
    return model.eval(), tokenizer
