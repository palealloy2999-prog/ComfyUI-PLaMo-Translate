import atexit
import os
from pathlib import Path, PureWindowsPath
import re
import threading

import folder_paths
from comfy import model_management
from .model_cache import ModelCache
from .. import setup_gguf
from . import default_model
from .default_model import traversable_directory
from .text_segments import translation_segments


LANGUAGES = {
    "ja": "日本語", "en": "英語", "zh-hans": "中国語（簡体字）", "zh-hant": "中国語（繁体字）",
    "ko": "韓国語", "ar": "アラビア語", "az": "アゼルバイジャン語", "be": "ベラルーシ語",
    "bg": "ブルガリア語", "bn": "ベンガル語", "ca": "カタルーニャ語", "ceb": "セブアノ語",
    "de": "ドイツ語", "es": "スペイン語", "et": "エストニア語", "eu": "バスク語",
    "fa": "ペルシア語", "fr": "フランス語", "gu": "グジャラート語", "he": "ヘブライ語",
    "hi": "ヒンディー語", "hr": "クロアチア語", "hu": "ハンガリー語", "hy": "アルメニア語",
    "id": "インドネシア語", "it": "イタリア語", "jv": "ジャワ語", "ka": "ジョージア語",
    "kk": "カザフ語", "km": "クメール語", "lt": "リトアニア語", "lv": "ラトビア語",
    "ml": "マラヤーラム語", "mr": "マラーティー語", "ms": "マレー語", "my": "ビルマ語",
    "ne": "ネパール語", "nl": "オランダ語", "pa": "パンジャーブ語", "pl": "ポーランド語",
    "ru": "ロシア語", "si": "シンハラ語", "sk": "スロバキア語", "sl": "スロベニア語",
    "sr": "セルビア語", "sw": "スワヒリ語", "ta": "タミル語", "te": "テルグ語",
    "th": "タイ語", "tl": "タガログ語", "ur": "ウルドゥー語", "uz": "ウズベク語", "vi": "ベトナム語",
}
LANGUAGE_OPTIONS = [f"{label} ({code})" for code, label in LANGUAGES.items()]
STOP = ("<|plamo:tag|>", "<|plamo:bos|>")
CONTROL = re.compile(r"(<\|plamo:[^|\s]{0,64}\|>)")
INFERENCE_LOCK = threading.RLock()
MODEL_CACHE = ModelCache(INFERENCE_LOCK)
atexit.register(MODEL_CACHE.clear)
CONTEXT_LIMIT = 8192


def check_interrupt(*args, **kwargs):
    model_management.throw_exception_if_processing_interrupted()
    return False


def language_code(value, auto=False):
    if auto and value == "Auto":
        return None
    for code, label in LANGUAGES.items():
        if value in (code, f"{label} ({code})"):
            return code
    raise ValueError(f"未対応の言語です: {value}")


def contained(root, path):
    root, path = Path(root).resolve(), Path(path).resolve()
    if not path.is_relative_to(root):
        raise ValueError("モデルのパスが models/LLM の外を参照しています。")
    return path


def model_path(identifier):
    root = Path(folder_paths.models_dir) / "LLM"
    if not identifier or "\x00" in identifier or PureWindowsPath(identifier).drive or PureWindowsPath(identifier).root or Path(identifier).is_absolute():
        raise ValueError("models/LLM からの相対モデル名を選択してください。")
    path = contained(root, root / identifier)
    if not path.exists():
        raise ValueError("モデルがありません。models/LLM に配置してください。")
    if path.is_file() and path.suffix.lower() == ".gguf":
        with path.open("rb") as stream:
            if stream.read(4) != b"GGUF":
                raise ValueError("有効なGGUFファイルではありません。")
        return path
    if path.is_file() and path.suffix.lower() == ".safetensors":
        from .safetensors.safetensors_loader import inspect_weights
        inspect_weights(path)
        return path
    if path.is_dir():
        from .safetensors.safetensors_loader import inspect_checkpoint
        inspect_checkpoint(path, root)
        return path
    raise ValueError("公式GGUFまたはSafetensorsモデル一式を選択してください。")


def list_models():
    root = Path(folder_paths.models_dir) / "LLM"
    found = []
    if root.is_dir():
        for directory, dirs, files in os.walk(root, followlinks=False):
            # os.walk on Windows can enter junctions even with followlinks=False.
            dirs[:] = [d for d in dirs if traversable_directory(Path(directory) / d)]
            folder_model = "model.safetensors.index.json" in files or ("config.json" in files and "model.safetensors" in files)
            excluded = set()
            if folder_model:
                from .safetensors.safetensors_loader import checkpoint_files
                try:
                    excluded = set(checkpoint_files(Path(directory), root))
                except (ValueError, OSError):
                    pass
            candidates = [Path(directory) / name for name in files if name.lower().endswith((".gguf", ".safetensors")) and (Path(directory) / name).resolve() not in excluded]
            if folder_model:
                candidates.append(Path(directory))
            for path in candidates:
                identifier = path.relative_to(root).as_posix()
                try:
                    model_path(identifier)
                except (ValueError, OSError):
                    continue
                found.append(identifier)
    return sorted(found)


def model_fingerprint(identifier):
    if identifier == default_model.DEFAULT:
        models = list_models()
        identifier = default_model.local_name(models)
        if identifier not in models:
            return "Q4_K_M-missing"
    path = model_path(identifier)
    root = Path(folder_paths.models_dir) / "LLM"
    if path.is_dir():
        from .safetensors.safetensors_loader import checkpoint_files
        paths = checkpoint_files(path, root)
        index = contained(root, path / "model.safetensors.index.json")
        if index.is_file():
            paths.append(index)
    else:
        paths = [path]
    if path.is_dir() or path.suffix.lower() == ".safetensors":
        config = contained(root, (path if path.is_dir() else path.parent) / "config.json")
        if config.is_file():
            paths.append(config)
    return [(str(p), p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ctime_ns) for p in paths]


def glossary_lines(value):
    in_comment = False
    for line in value.splitlines():
        if not in_comment and line.lstrip().startswith(("//", "#")):
            continue
        pieces, position = [], 0
        while position < len(line):
            if in_comment:
                end = line.find("*/", position)
                if end < 0:
                    break
                position = end + 2
                in_comment = False
            else:
                start = line.find("/*", position)
                if start < 0:
                    pieces.append(line[position:])
                    break
                pieces.append(line[position:start])
                position = start + 2
                in_comment = True
        cleaned = "".join(pieces)
        if not cleaned.lstrip().startswith(("//", "#")):
            yield cleaned


def parse_glossary(value):
    terms, seen = [], set()
    for line in glossary_lines(value or ""):
        if not line.strip():
            continue
        source, separator, target = line.partition(",")
        source, target = source.strip(), target.strip()
        target = target.rstrip(", \t")
        if not separator or not source or not target or source in seen:
            continue
        seen.add(source)
        terms.append((source, target))
    return terms


def prompt_segments(text, source_language, target_language, glossary=None, context=None):
    source = language_code(source_language, auto=True)
    target = language_code(target_language)
    terms = parse_glossary(glossary)
    parts = [(True, "<|plamo:tag|>dataset<|plamo:msg|>translation")]
    if context and context.strip():
        parts += [(True, "<|plamo:tag|>context<|plamo:msg|>"), (False, context)]
    if terms:
        parts.append((True, "<|plamo:tag|>glossary"))
        for original, translated in terms:
            parts += [(True, "<|plamo:index|>"), (False, original), (True, "<|plamo:item|>"), (False, translated)]
    header = "<|plamo:tag|>input"
    if source:
        header += f"<|plamo:key|>lang<|plamo:val|>{source}"
    parts += [(True, header + "<|plamo:msg|>"), (False, text), (True, f"<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>{target}<|plamo:msg|>")]
    return parts


def encode_segments(parts, encode, bos_id):
    tokens = [bos_id]
    for structural, text in parts:
        if structural:
            tokens.extend(encode(text, True))
        else:
            # Split literal control tokens before either tokenizer sees them.
            for piece in CONTROL.split(text):
                if CONTROL.fullmatch(piece):
                    for char in piece:
                        tokens.extend(encode(char, False))
                elif piece:
                    tokens.extend(encode(piece, False))
    return tokens


def generation_budget(size, limit):
    if size >= limit:
        raise ValueError(f"入力がコンテキスト上限を超えています（{size} / {limit}トークン）。原文やオプションを短くしてください。")
    return min(4096, limit - size)


def retained_model_key(path, device, keep_alive):
    if not keep_alive:
        return None
    identifier = Path(path).relative_to(Path(folder_paths.models_dir) / "LLM").as_posix()
    return (str(Path(path).resolve()), str(device), model_fingerprint(identifier))


def translate_gguf(path, parts, device="CUDA", keep_alive=0):
    return translate_gguf_segments(path, [parts], device, keep_alive)[0]


def gguf_runtime(device):
    try:
        from llama_cpp import Llama, llama_supports_gpu_offload
    except (ImportError, OSError) as error:
        if isinstance(error, ModuleNotFoundError) and error.name == "llama_cpp":
            message = setup_gguf.prepare_missing_runtime(device, check_interrupt)
            if message:
                raise RuntimeError(message) from error
        raise RuntimeError("llama-cpp-python を読み込めません。READMEの setup_gguf.py を確認してください。") from error
    if device == "CUDA" and not llama_supports_gpu_offload():
        raise RuntimeError("GGUFのGPU実行には対応するGPUとCUDA等の対応ビルドが必要です。CPUを選ぶかREADMEを確認してください。")
    return Llama


def translate_gguf_segments(path, prompts, device="CUDA", keep_alive=0):
    Llama = gguf_runtime(device)
    key = retained_model_key(path, device, keep_alive)
    def load():
        check_interrupt()
        return Llama(model_path=str(path), n_ctx=CONTEXT_LIMIT, n_gpu_layers=-1 if device == "CUDA" else 0, offload_kqv=device == "CUDA", verbose=False)
    with MODEL_CACHE.use(key, load, lambda model: model.close(), keep_alive) as model:
        architecture = model.metadata.get("general.architecture", "")
        if architecture != "plamo3":
            raise ValueError("PLaMo 3アーキテクチャのGGUFを選択してください。")
        limit = min(CONTEXT_LIMIT, int(model.metadata.get(f"{architecture}.context_length", CONTEXT_LIMIT)), 32768)
        results = []
        for parts in prompts:
            check_interrupt()
            model.reset()
            tokens = encode_segments(parts, lambda s, special: model.tokenize(s.encode("utf-8"), add_bos=False, special=special), model.token_bos())
            result = model.create_completion(prompt=tokens, max_tokens=generation_budget(len(tokens), limit), temperature=0, stop=list(STOP), stopping_criteria=check_interrupt)
            check_interrupt()
            choice = result["choices"][0]
            if choice["finish_reason"] == "length":
                raise RuntimeError("訳文が出力上限で打ち切られました。原文を分割してください。")
            results.append(choice["text"])
        return results


def translate_safetensors(path, parts, device="CUDA", keep_alive=0):
    return translate_safetensors_segments(path, [parts], device, keep_alive)[0]


def translate_safetensors_segments(path, prompts, device="CUDA", keep_alive=0):
    try:
        import torch
        from .safetensors.safetensors_loader import load_model
    except ImportError as error:
        raise RuntimeError("Safetensorsには Transformers と tokenizers が必要です。READMEを確認してください。") from error
    if device == "CUDA":
        target = model_management.get_torch_device()
        if target.type == "cpu":
            raise RuntimeError("GPUを使用できません。CPUを選ぶかComfyUIの起動設定を確認してください。")
    else:
        target = torch.device("cpu")
    check_interrupt()
    key = retained_model_key(path, target, keep_alive)
    with MODEL_CACHE.use(key, lambda: load_model(path, device=target), lambda resource: None, keep_alive) as (model, tokenizer):
        model.to(target)
        return [complete_safetensors(model, tokenizer, parts, target) for parts in prompts]


def complete_safetensors(model, tokenizer, parts, target):
    import torch
    from transformers import StoppingCriteriaList

    check_interrupt()
    tokens = encode_segments(parts, lambda s, special: tokenizer.encode(s, add_special_tokens=False), tokenizer.bos_token_id)
    limit = min(CONTEXT_LIMIT, model.config.max_position_embeddings, 32768)
    count = generation_budget(len(tokens), limit)
    inputs = torch.tensor([tokens], dtype=torch.long, device=model.device)
    stop_ids = [tokenizer.convert_tokens_to_ids(token) for token in STOP]
    if target.type == "cuda" and model.plamo_native_decode:
        from .safetensors.generation import generate
        output = generate(model, inputs, count, stop_ids)
    else:
        output = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs), do_sample=False, max_new_tokens=count, eos_token_id=stop_ids, pad_token_id=tokenizer.pad_token_id, stopping_criteria=StoppingCriteriaList([check_interrupt]))
    check_interrupt()
    generated = output[0, len(tokens):].tolist()
    if not generated or generated[-1] not in stop_ids:
        raise RuntimeError("訳文が出力上限で打ち切られました。原文を分割してください。")
    return tokenizer.decode(generated[:-1], skip_special_tokens=True)


def translate(text, source_language, target_language, model, glossary=None, context=None, device="CUDA", keep_alive=0):
    if type(keep_alive) is not int or not 0 <= keep_alive <= 2147483647:
        raise ValueError("keep_alive must be an integer between 0 and 2147483647 milliseconds")
    if not text.strip():
        return ""
    if device not in ("CUDA", "CPU"):
        raise ValueError("device must be CUDA or CPU")
    segments = translation_segments(text, source_language, target_language, LANGUAGES)
    if segments is None:
        prompts = [prompt_segments(text, source_language, target_language, glossary, context)]
    else:
        prompts = [prompt_segments(segment.text, segment.source, segment.target, glossary, context) for segment in segments if segment.target is not None]
        if not prompts:
            return text
    with INFERENCE_LOCK:
        try:
            if model == default_model.DEFAULT:
                models = list_models()
                identifier = default_model.local_name(models)
                if identifier not in models:
                    default_model.download(folder_paths.models_dir, check_interrupt)
                path = model_path(identifier)
                info = path.stat()
                default_model.verify(path, info.st_size, info.st_mtime_ns, info.st_ctime_ns, check_interrupt)
            else:
                path = model_path(model)
            if path.is_file() and path.suffix.lower() == ".gguf":
                results = translate_gguf_segments(path, prompts, device, keep_alive)
            else:
                results = translate_safetensors_segments(path, prompts, device, keep_alive)
            if segments is None:
                return results[0]
            translated = iter(results)
            return "".join(next(translated).strip() if segment.target is not None else segment.text for segment in segments)
        except BaseException:
            MODEL_CACHE.clear()
            raise
