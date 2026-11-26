from helix.bench.model import MAX_NEW_TOKENS, ModelSmoke
from helix.schemas import WorkloadInfo


def inspect_kv(cache, model_config, expected_tokens, runtime):
    from transformers.cache_utils import DynamicCache, DynamicLayer

    if type(cache) is not DynamicCache or len(cache.layers) != model_config.num_hidden_layers:
        raise ValueError("Expected the reference model's complete DynamicCache")
    shape = [1, model_config.num_key_value_heads, expected_tokens, model_config.head_dim]
    layers = []
    for index, layer in enumerate(cache.layers):
        if type(layer) is not DynamicLayer or layer.get_seq_length() != expected_tokens:
            raise ValueError("Expected non-sliding KV layers at the forwarded sequence length")
        key, value = layer.keys, layer.values
        if list(key.shape) != shape or list(value.shape) != shape:
            raise ValueError("KV shapes differ from the model's grouped-query attention config")
        if any(
            tensor.dtype != runtime.torch.float32 or tensor.device.type != runtime.info.resolved
            for tensor in (key, value)
        ):
            raise ValueError("KV dtype/device differs from the reference execution policy")
        layers.append(
            {
                "layer": index,
                "key_shape": list(key.shape),
                "value_shape": list(value.shape),
                "dtype": str(key.dtype).removeprefix("torch."),
                "device": str(key.device),
                "logical_bytes": key.numel() * key.element_size()
                + value.numel() * value.element_size(),
            }
        )
    return {
        "sequence_tokens": expected_tokens,
        "logical_bytes": sum(layer["logical_bytes"] for layer in layers),
        "layers": layers,
    }


def manual_greedy(
    model,
    inputs,
    *,
    max_new_tokens,
    eos_token_id,
    use_cache,
    context_limit,
    runtime,
    context,
):
    """Reference float32 Llama decoding for one unpadded or left-padded request."""
    torch = runtime.torch
    mode = "cached" if use_cache else "uncached"
    tokens, logits = [], []
    observation = {"generated_token_ids": tokens, "steps": []}
    context.outputs.setdefault("manual", {})[mode] = observation
    with context.phase(f"{mode}.validate"):
        if model.config.model_type != "llama" or type(use_cache) is not bool:
            raise ValueError(
                "Manual decoding requires the reference Llama and a boolean cache mode"
            )
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= MAX_NEW_TOKENS:
            raise ValueError(f"max_new_tokens must be between 1 and {MAX_NEW_TOKENS}")
        if type(context_limit) is not int or not 1 <= context_limit <= 2048:
            raise ValueError("context_limit must be between 1 and 2048")
        if eos_token_id is not None and (
            type(eos_token_id) is not int or not 0 <= eos_token_id < model.config.vocab_size
        ):
            raise ValueError("eos_token_id must be a vocabulary ID or None")
        ids, mask = inputs["input_ids"], inputs["attention_mask"]
        if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] < 1 or mask.shape != ids.shape:
            raise ValueError("Expected one nonempty input sequence and a matching attention mask")
        if any(
            tensor.dtype != torch.long or tensor.device.type != runtime.info.resolved
            for tensor in (ids, mask)
        ):
            raise ValueError("Input IDs/mask must be int64 on the selected device")
        if not bool(((mask == 0) | (mask == 1)).all().item()) or not bool(mask[0, -1].item()):
            raise ValueError("Mask must be binary and end with an unpadded token")
        if bool((mask[:, 1:] < mask[:, :-1]).any().item()):
            raise ValueError("Only contiguous left padding is supported")
        if ids.shape[1] + max_new_tokens > context_limit:
            raise ValueError("Prompt width plus output allowance exceeds the context policy")
        prompt_width = ids.shape[1]
        ids, mask = ids.clone(), mask.clone()

    cache = output = None
    try:
        with torch.inference_mode():
            for step in range(max_new_tokens):
                positions = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 0)
                query = ids[:, -1:] if use_cache and step else ids
                query_positions = positions[:, -query.shape[1] :]
                phase = f"{mode}.prefill" if step == 0 else f"{mode}.decode"
                with context.phase(
                    phase, synchronize=runtime.synchronize, clock_kind=runtime.info.timing_mode
                ):
                    output = model(
                        input_ids=query,
                        attention_mask=mask,
                        position_ids=query_positions,
                        past_key_values=cache,
                        use_cache=use_cache,
                        logits_to_keep=1,
                        return_dict=True,
                    )
                forward_phase_id = context.phases[-1].phase_id
                with context.phase(f"{mode}.observe"):
                    next_logits = output.logits[:, -1, :]
                    if next_logits.device.type != runtime.info.resolved or not bool(
                        torch.isfinite(next_logits).all().item()
                    ):
                        raise RuntimeError(
                            "Manual decoding produced non-finite or misplaced logits"
                        )
                    cache = output.past_key_values
                    if not use_cache and cache is not None:
                        raise RuntimeError("Uncached decoding unexpectedly retained KV state")
                    kv = (
                        inspect_kv(cache, model.config, prompt_width + step, runtime)
                        if use_cache
                        else None
                    )
                    token = int(next_logits.argmax(-1).item())
                    logits.append(next_logits.detach().clone())
                    tokens.append(token)
                    observation["steps"].append(
                        {
                            "phase_id": forward_phase_id,
                            "query_tokens": query.shape[1],
                            "attention_tokens": mask.shape[1],
                            "last_position_id": int(query_positions[0, -1].item()),
                            "kv": kv,
                        }
                    )
                output = None
                if token == eos_token_id or len(tokens) == max_new_tokens:
                    observation["finish_reason"] = "eos" if token == eos_token_id else "length"
                    break
                ids = torch.cat((ids, ids.new_tensor([[token]])), dim=1)
                mask = torch.cat((mask, mask.new_ones((1, 1))), dim=1)
        return tokens, logits
    finally:
        cache = output = None


class DecodeCheck(ModelSmoke):
    info = WorkloadInfo(name="decode-check", version="1", kind="decode_validation")

    def generate(self, model, tokenizer, inputs, context, first_token):
        reference = super().generate(model, tokenizer, inputs, context, first_token)
        context.outputs["library_token_ids"] = reference["generated_token_ids"]
        cached = uncached = None
        try:
            cached = manual_greedy(
                model,
                inputs,
                max_new_tokens=context.outputs["generation"]["max_new_tokens"],
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
                context_limit=self.profile.context_limit,
                runtime=self.runtime,
                context=context,
            )
            uncached = manual_greedy(
                model,
                inputs,
                max_new_tokens=context.outputs["generation"]["max_new_tokens"],
                eos_token_id=tokenizer.eos_token_id,
                use_cache=False,
                context_limit=self.profile.context_limit,
                runtime=self.runtime,
                context=context,
            )
            with context.phase("compare"):
                if cached[0] != reference["generated_token_ids"] or uncached[0] != cached[0]:
                    raise RuntimeError("Cached, uncached and library token sequences differ")
                errors = []
                for cached_logits, uncached_logits in zip(cached[1], uncached[1], strict=True):
                    if (
                        cached_logits.shape != uncached_logits.shape
                        or not self.runtime.torch.allclose(
                            cached_logits, uncached_logits, rtol=1e-4, atol=1e-4
                        )
                    ):
                        raise RuntimeError("Cached and uncached logits differ beyond tolerance")
                    errors.append(float((cached_logits - uncached_logits).abs().max().item()))
                context.outputs["comparison"] = {
                    "tokens_equal": True,
                    "logits_close": True,
                    "rtol": 1e-4,
                    "atol": 1e-4,
                    "max_abs_error_by_step": errors,
                }
            return reference
        finally:
            cached = uncached = None
