import torch
import comfy_kitchen
from comfy import ops, rmsnorm
from comfy.quant_ops import QuantizedTensor, get_layout_class
from comfy.ldm.modules.attention import AttentionTensorContainer, ComfyAttention, optimized_attention
from .generation import DecodeState


def attention_type(base):
    class PLaMoAttention(base):
        def __init__(self, config, layer_idx):
            super().__init__(config, layer_idx)
            self.comfy_attention = ComfyAttention()

        def forward(self, hidden_states, attention_mask=None, past_states=None, output_attentions=False):
            if not isinstance(past_states, DecodeState):
                return super().forward(hidden_states, attention_mask, past_states, output_attentions)
            batch, length, _ = hidden_states.shape
            q, k, v = self.qkv_proj(hidden_states).split((self.q_proj_dim, self.k_proj_dim, self.v_proj_dim), dim=-1)
            q = self.q_norm(q.view(batch, length, self.q_num_heads, self.qk_dim).transpose(1, 2))
            k = self.k_norm(k.view(batch, length, self.k_num_heads, self.qk_dim).transpose(1, 2))
            v = v.view(batch, length, self.v_num_heads, self.v_dim).transpose(1, 2)
            if self.full_attn:
                if past_states.prefill:
                    q, k = past_states.rotate(q, k, True)
                else:
                    frequencies = past_states.query_frequencies[True]
                    q, k = comfy_kitchen.apply_rope_split_half(q, k, frequencies)
                k, v = past_states.update(k, v, self)
            else:
                k, v = past_states.update(k, v, self)
                q, k = past_states.rotate(q, k, False)
            output = optimized_attention(AttentionTensorContainer(q), AttentionTensorContainer(k), AttentionTensorContainer(v), self.q_num_heads,
                                         mask=past_states.mask(self.full_attn), skip_reshape=True, skip_output_reshape=True,
                                         enable_gqa=True, preferred_attention=self.comfy_attention)
            output = output.transpose(1, 2).reshape(batch, length, self.q_proj_dim)
            return self.o_proj(output), None, past_states

    return PLaMoAttention


def nvfp4_linear_type(dtype, device):
    base = ops.mixed_precision_ops({}, compute_dtype=dtype, disabled=ops.get_disabled_quant_formats(device)).Linear

    class NVFP4Linear(base):
        def _forward(self, input, weight, bias):
            if not isinstance(input, QuantizedTensor) or not isinstance(weight, QuantizedTensor):
                raise RuntimeError("NVFP4のネイティブ演算を使用できません。重みの自動展開は行いません。")
            layout = get_layout_class(self.layout_type)
            a, scale_a, blocks_a = layout.get_plain_tensors(input)
            b, scale_b, blocks_b = layout.get_plain_tensors(weight)
            result = comfy_kitchen.scaled_mm_nvfp4(a, b, scale_a, scale_b, blocks_a, blocks_b, bias=bias, out_dtype=dtype)
            return result[:input.shape[0], :self.out_features]

    return NVFP4Linear


class PLaMoRMSNorm(torch.nn.Module):
    def __init__(self, original):
        super().__init__()
        self.weight = original.weight
        self.variance_epsilon = original.variance_epsilon
        self.offset = original.offset

    def forward(self, x):
        # Keep the checkpoint's offset and the rounding before weight multiplication.
        return rmsnorm.rms_norm(x.float(), eps=self.variance_epsilon).to(x.dtype) * (self.offset + self.weight)
