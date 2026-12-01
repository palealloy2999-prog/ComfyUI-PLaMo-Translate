from comfy_api.latest import io
from .translation import LANGUAGE_OPTIONS, list_models, model_fingerprint, translate


class PLaMoTranslate(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="PalealloyPLaMoTranslate", display_name="PLaMo Translate", category="text/translation",
            is_output_node=True,
            inputs=[
                io.Combo.Input("source_language", display_name="入力言語", options=["Auto"] + LANGUAGE_OPTIONS, default="Auto"),
                io.String.Input("text", display_name="原文", multiline=True, default="", dynamic_prompts=False),
                io.Combo.Input("target_language", display_name="翻訳先言語", options=LANGUAGE_OPTIONS, default="英語 (en)"),
                io.Combo.Input("model", display_name="モデル選択", options=list_models() or ["（モデル未配置）"]),
                io.String.Input("glossary", optional=True, force_input=True, tooltip="1行につき 原語,訳語"),
                io.String.Input("context", optional=True, force_input=True, tooltip="翻訳用途や前後関係"),
                io.Combo.Input("device", display_name="実行デバイス", options=["CUDA", "CPU"], default="CUDA", optional=True),
                io.Int.Input("keep_alive", display_name="モデル保持時間 (ms)", default=0, min=0, max=2147483647, step=1000, optional=True,
                             tooltip="翻訳終了後にモデルを保持する時間（ミリ秒）。0は即解放。再利用時は保持時間を更新します。"),
            ],
            outputs=[io.String.Output("text"), io.String.Output("translate_text")],
        )

    @classmethod
    def fingerprint_inputs(cls, text, model, **kwargs):
        return model_fingerprint(model) if text.strip() else "empty"

    @classmethod
    def execute(cls, source_language, text, target_language, model, glossary=None, context=None, device="CUDA", keep_alive=0):
        result = translate(text, source_language, target_language, model, glossary, context, device=device, keep_alive=keep_alive)
        return io.NodeOutput(text, result, ui={"translation": [result]})
