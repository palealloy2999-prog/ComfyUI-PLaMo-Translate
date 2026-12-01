# PFN PLaMo 3 support files

Unmodified files from `pfnet/plamo-3-translate-0.8b` at revision
`c5a33c561bc6a4fbac38c3460bbb384e15c0b231`:

- `modeling_plamo.py`
- `tokenization_plamo.py`
- `tokenizer.jsonl`

Source: https://huggingface.co/pfnet/plamo-3-translate-0.8b/tree/c5a33c561bc6a4fbac38c3460bbb384e15c0b231

The original `LICENSE/en` and `LICENSE/ja` are included as `LICENSE_en` and
`LICENSE_ja`. These support files follow the PLaMo Community License.
No model weights are included. The node validates the support file hashes
before loading; it never imports executable code from a model directory.

Runtime tokenization uses `../tokenizer.py` with this vocabulary and the Rust
Unigram engine. `tokenization_plamo.py` is retained as the pinned test reference.
