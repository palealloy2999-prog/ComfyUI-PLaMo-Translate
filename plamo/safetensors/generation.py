import torch
import comfy_kitchen as kitchen
from comfy import model_management, model_prefetch
from comfy.cli_args import args


class DecodeState:
    """KV buffers, masks and rotary tables owned by one translation."""

    def __init__(self, model, capacity, input_length):
        self.prefill = True
        self.position = torch.tensor([input_length], device=model.device, dtype=torch.long)
        self.keys, self.values = [], []
        self.indices, self.frequencies = {}, {}
        self.prefill_masks, self.decode_masks, self.query_frequencies = {}, {}, {}
        config = model.config
        self.window = config.window_size
        for layer in model.model.layers.layers:
            attention = layer.mixer
            full = attention.full_attn
            size = capacity if full else min(capacity, self.window)
            shape = (1, config.num_key_value_heads, size, config.head_dim)
            # Unused slots are masked, but must be finite before rotary/attention.
            self.keys.append(torch.zeros(shape, device=model.device, dtype=model.dtype))
            self.values.append(torch.zeros(shape, device=model.device, dtype=model.dtype))
            if full not in self.frequencies:
                self.indices[full] = torch.arange(size, device=model.device)
                cos, sin = attention.rotary_emb(self.keys[-1], seq_len=capacity)
                half = config.head_dim // 2
                cos, sin = cos[..., :half], sin[..., :half]
                self.frequencies[full] = torch.stack((torch.stack((cos, -sin), -1), torch.stack((sin, cos), -1)), -2)
                positions = torch.arange(input_length, device=model.device)
                allowed = positions[None, :] <= positions[:, None]
                if not full:
                    allowed &= positions[None, :] > positions[:, None] - self.window
                self.prefill_masks[full] = allowed[None, None]
                self.decode_masks[full] = torch.empty((1, 1, 1, size), device=model.device, dtype=torch.bool)
                self.query_frequencies[full] = torch.empty_like(self.frequencies[full][:, :, :1])

    def prepare(self):
        if not self.prefill:
            for full, indices in self.indices.items():
                position = self.position if full else self.position.clamp(max=len(indices) - 1)
                self.decode_masks[full].copy_((indices <= position)[None, None, None, :])
                self.query_frequencies[full].copy_(self.frequencies[full].index_select(2, position))

    def update(self, key, value, layer):
        full = layer.full_attn
        keys, values = self.keys[layer.layer_idx], self.values[layer.layer_idx]
        size = keys.shape[2]
        if self.prefill:
            count = min(key.shape[2], size)
            index = torch.arange(key.shape[2] - count, key.shape[2], device=key.device) % size
            keys.index_copy_(2, index, key[:, :, -count:])
            values.index_copy_(2, index, value[:, :, -count:])
            return key, value
        index = self.position if full else self.position % size
        keys.index_copy_(2, index, key)
        values.index_copy_(2, index, value)
        if full:
            return keys, values
        order = (self.indices[False] + (self.position + 1 - size).clamp(min=0)) % size
        return keys.index_select(2, order), values.index_select(2, order)

    def mask(self, full):
        if self.prefill:
            return self.prefill_masks[full]
        return self.decode_masks[full]

    def rotate(self, query, key, full):
        table = self.frequencies[full]
        if self.prefill:
            return kitchen.apply_rope_split_half(query, key, table[:, :, :query.shape[2]])
        query = kitchen.apply_rope_split_half1(query, self.query_frequencies[full])
        key = kitchen.apply_rope_split_half1(key, table[:, :, :key.shape[2]])
        return query, key


def _next_token(model, input_ids, state):
    state.prepare()
    hidden = model.model.embed_tokens(input_ids)
    layers = model.model.layers.layers
    queue = model_prefetch.make_prefetch_queue(list(layers), hidden.device, {})
    for layer in layers:
        model_prefetch.prefetch_queue_pop(queue, hidden.device, layer, hidden.dtype)
        hidden = layer(hidden, past_state=state)[0]
    model_prefetch.prefetch_queue_pop(queue, hidden.device, None)
    hidden = model.model.norm(hidden[:, -1:])
    return model.lm_head(hidden)[..., :model.config.vocab_size].argmax(-1)


def generate(model, input_ids, max_new_tokens, stop_ids, use_cuda_graph=True):
    input_length = input_ids.shape[1]
    capacity = input_length + max_new_tokens
    state = DecodeState(model, capacity, input_length)
    output = torch.empty((1, capacity), device=input_ids.device, dtype=input_ids.dtype)
    output[:, :input_length].copy_(input_ids)
    model_management.throw_exception_if_processing_interrupted()
    token = _next_token(model, input_ids, state)
    state.prefill = False
    state.prefill_masks.clear()
    graph = None
    static_input = torch.empty_like(token)
    static_output = torch.empty_like(token)
    for step in range(max_new_tokens):
        model_management.throw_exception_if_processing_interrupted()
        output[:, input_length + step:input_length + step + 1].copy_(token)
        if token.item() in stop_ids or step + 1 == max_new_tokens:
            return output[:, :input_length + step + 1]
        static_input.copy_(token)
        if use_cuda_graph and not args.disable_cuda_graphs and not args.disable_comfy_compiler:
            if graph is None:
                stream = torch.cuda.Stream(device=input_ids.device)
                stream.wait_stream(torch.cuda.current_stream(input_ids.device))
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        _next_token(model, static_input, state)
                torch.cuda.current_stream(input_ids.device).wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    # Keep graph-created temporaries inside capture; the output
                    # buffer itself must outlive all replays on either allocator.
                    static_output.copy_(_next_token(model, static_input, state))
            graph.replay()
            token = static_output
        else:
            token = _next_token(model, static_input, state)
        state.position.add_(1)
