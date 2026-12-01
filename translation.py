import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
import threading

import folder_paths


REVISION = "c5a33c561bc6a4fbac38c3460bbb384e15c0b231"
OFFICIAL_FILES = {
    "config.json": "b825929ff52a9b94f911df21622cde1a2edf0a71c0710ab06b0dc60c83cacbd0",
    "modeling_plamo.py": "498ff5f52b565315325ffff29b6c5e628a55156a4df5cd2bacb48a9c8697f32b",
    "tokenization_plamo.py": "68b769d516541603857ce9d2813e48193efe41abb64c1091311b973d491724d9",
    "tokenizer_config.json": "5468ed5c68b5cf4cf971bcb34be6bfbfd749fe30cc5bc65ace5835ae3bff65b3",
    "generation_config.json": "0410d30499cd9db0a83ecbd59a2811b1c4f63f7c9412126a43e8d2b96ec44a85",
    "special_tokens_map.json": "1004b03ad5c184693765d25d8d682e831727b43b84e321fc9dc14d9ef3d1466a",
}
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
INFERENCE_LOCK = threading.Lock()
CONTEXT_LIMIT = 8192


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
        from .safetensors_loader import inspect_weights
        inspect_weights(path)
        return path
    if path.is_dir():
        from .safetensors_loader import inspect_weights
        inspect_weights(contained(root, path / "model.safetensors"))
        return path
    raise ValueError("公式GGUFまたはSafetensorsモデル一式を選択してください。")


def list_models():
    root = Path(folder_paths.models_dir) / "LLM"
    found = []
    if root.is_dir():
        for directory, dirs, files in os.walk(root, followlinks=False):
            # os.walk on Windows can enter junctions even with followlinks=False.
            dirs[:] = [d for d in dirs if not (Path(directory) / d).is_junction() and not (Path(directory) / d).is_symlink()]
            folder_model = "config.json" in files and "model.safetensors" in files
            candidates = [Path(directory) / name for name in files if name.lower().endswith((".gguf", ".safetensors")) and not (folder_model and name == "model.safetensors")]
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
    path = model_path(identifier)
    paths = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
    config = contained(Path(folder_paths.models_dir) / "LLM", path.parent / "config.json")
    if path.is_file() and path.suffix.lower() == ".safetensors" and config.is_file():
        paths.append(config)
    return [(str(p.relative_to(path.parent)), p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ctime_ns) for p in paths]


def parse_glossary(value):
    terms, seen = [], set()
    for number, line in enumerate((value or "").splitlines(), 1):
        if not line.strip():
            continue
        source, separator, target = line.partition("=>")
        source, target = source.strip(), target.strip()
        if not separator or not source or not target:
            raise ValueError(f"用語集の{number}行目: 原語 => 訳語 の形式で入力してください。")
        if source in seen:
            raise ValueError(f"用語集の{number}行目: 原語「{source}」が重複しています。")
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


def translate_gguf(path, parts):
    try:
        from llama_cpp import Llama
    except ImportError as error:
        raise RuntimeError("GGUFにはPLaMo 3対応の llama-cpp-python が必要です。READMEを確認してください。") from error
    model = Llama(model_path=str(path), n_ctx=CONTEXT_LIMIT, n_gpu_layers=0, verbose=False)
    try:
        architecture = model.metadata.get("general.architecture", "")
        if architecture != "plamo3":
            raise ValueError("PLaMo 3アーキテクチャのGGUFを選択してください。")
        tokens = encode_segments(parts, lambda s, special: model.tokenize(s.encode("utf-8"), add_bos=False, special=special), model.token_bos())
        limit = min(CONTEXT_LIMIT, int(model.metadata.get(f"{architecture}.context_length", CONTEXT_LIMIT)), 32768)
        result = model.create_completion(prompt=tokens, max_tokens=generation_budget(len(tokens), limit), temperature=0, stop=list(STOP))
        choice = result["choices"][0]
        if choice["finish_reason"] == "length":
            raise RuntimeError("訳文が出力上限で打ち切られました。原文を分割してください。")
        return choice["text"]
    finally:
        model.close()


def translate_safetensors(path, parts):
    try:
        import torch
        from .safetensors_loader import load_model
    except ImportError as error:
        raise RuntimeError("Safetensorsには Transformers と numba が必要です。READMEを確認してください。") from error
    model, tokenizer = load_model(path)
    try:
        tokens = encode_segments(parts, lambda s, special: tokenizer.encode(s, add_special_tokens=False), tokenizer.bos_token_id)
        limit = min(CONTEXT_LIMIT, model.config.max_position_embeddings, 32768)
        count = generation_budget(len(tokens), limit)
        inputs = torch.tensor([tokens], dtype=torch.long, device=model.device)
        stop_ids = [tokenizer.convert_tokens_to_ids(token) for token in STOP]
        output = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs), do_sample=False, max_new_tokens=count, eos_token_id=stop_ids, pad_token_id=tokenizer.pad_token_id)
        generated = output[0, len(tokens):].tolist()
        if not generated or generated[-1] not in stop_ids:
            raise RuntimeError("訳文が出力上限で打ち切られました。原文を分割してください。")
        return tokenizer.decode(generated[:-1], skip_special_tokens=True)
    finally:
        del model, tokenizer


def translate(text, source_language, target_language, model, glossary=None, context=None):
    if not text.strip():
        return ""
    parts = prompt_segments(text, source_language, target_language, glossary, context)
    with INFERENCE_LOCK:
        path = model_path(model)
        if path.is_file() and path.suffix.lower() == ".gguf":
            return translate_gguf(path, parts)
        return translate_safetensors(path, parts)
