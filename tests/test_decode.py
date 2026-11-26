import gc
import os
import weakref

import pytest

from helix.artifacts import JsonlWriter, read_jsonl
from helix.bench.base import CaseContext
from helix.bench.decode import DecodeCheck, inspect_kv, manual_greedy
from helix.bench.inspect import inspect_run
from helix.bench.model import PROMPT
from helix.bench.runner import run_benchmark
from helix.devices import tensor_runtime
from helix.events import EventSink
from helix.timing import HostClock

pytestmark = [pytest.mark.model, pytest.mark.tensor]


@pytest.fixture
def prepared_model(model_snapshot):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    runtime = tensor_runtime(os.environ.get("HELIX_TEST_DEVICE", "cpu"))
    tokenizer = AutoTokenizer.from_pretrained(model_snapshot, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_snapshot,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            dtype=runtime.torch.float32,
            attn_implementation="eager",
        )
        .to(runtime.device)
        .eval()
    )
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPT}], tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(runtime.device)
    return model, tokenizer, inputs, runtime


@pytest.fixture
def context(tmp_path):
    writer = JsonlWriter(tmp_path / "events.jsonl")
    clock = HostClock()
    try:
        yield CaseContext(
            "test-request", EventSink(writer, "test-run", clock, clock.now_ns()), clock
        )
    finally:
        writer.close()


@pytest.mark.parametrize("padding", [0, 3])
@pytest.mark.parametrize("allowance", [1, 4, 16])
def test_cached_uncached_library_agree_and_forward_exactly_once_per_token(
    prepared_model, context, padding, allowance
):
    model, tokenizer, inputs, runtime = prepared_model
    torch = runtime.torch
    unpadded_width = inputs.input_ids.shape[1]
    if padding:
        inputs["input_ids"] = torch.cat(
            (inputs.input_ids.new_full((1, padding), tokenizer.pad_token_id), inputs.input_ids),
            dim=1,
        )
        inputs["attention_mask"] = torch.cat(
            (inputs.attention_mask.new_zeros((1, padding)), inputs.attention_mask), dim=1
        )
    originals = {name: tensor.clone() for name, tensor in inputs.items()}
    width = inputs.input_ids.shape[1]
    with torch.inference_mode():
        reference = model.generate(
            **inputs,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            max_new_tokens=allowance,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            return_dict_in_generate=True,
            output_logits=True,
        )
    expected = reference.sequences[0, width:].tolist()
    for use_cache, mode in [(True, "cached"), (False, "uncached")]:
        actual_queries = []

        def record_query(module, args, kwargs, queries=actual_queries):
            queries.append(kwargs["input_ids"].shape[1])

        handle = model.register_forward_pre_hook(record_query, with_kwargs=True)
        try:
            tokens, logits = manual_greedy(
                model,
                inputs,
                max_new_tokens=allowance,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=use_cache,
                context_limit=width + allowance,
                runtime=runtime,
                context=context,
            )
        finally:
            handle.remove()
        assert tokens == expected
        assert len(actual_queries) == len(tokens)
        assert actual_queries == (
            [width] + [1] * (len(tokens) - 1)
            if use_cache
            else list(range(width, width + len(tokens)))
        )
        for actual, oracle in zip(logits, reference.logits, strict=True):
            torch.testing.assert_close(actual, oracle, rtol=1e-4, atol=1e-4)
        record = context.outputs["manual"][mode]
        assert record["finish_reason"] == (
            "eos" if expected[-1] == tokenizer.eos_token_id else "length"
        )
        for index, step in enumerate(record["steps"]):
            assert step["query_tokens"] == actual_queries[index]
            assert step["last_position_id"] == unpadded_width + index - 1
            assert step["attention_tokens"] == width + index
            if use_cache:
                kv = step["kv"]
                assert kv["sequence_tokens"] == width + index
                assert kv["logical_bytes"] == 2 * 30 * 3 * (width + index) * 64 * 4
                assert len(kv["layers"]) == 30
                assert all(
                    layer["key_shape"] == layer["value_shape"] == [1, 3, width + index, 64]
                    for layer in kv["layers"]
                )
            else:
                assert step["kv"] is None
    for name, tensor in inputs.items():
        assert torch.equal(tensor, originals[name])


def test_eos_as_first_generated_token_does_not_run_an_extra_forward(prepared_model, context):
    model, _, inputs, runtime = prepared_model
    with runtime.torch.inference_mode():
        first = int(model(**inputs).logits[0, -1].argmax().item())
    for use_cache in (True, False):
        calls = []
        handle = model.register_forward_pre_hook(lambda *args, calls=calls: calls.append(True))
        try:
            tokens, _ = manual_greedy(
                model,
                inputs,
                max_new_tokens=16,
                eos_token_id=first,
                use_cache=use_cache,
                context_limit=2048,
                runtime=runtime,
                context=context,
            )
        finally:
            handle.remove()
        assert len(calls) == 1
        assert tokens == [first]
        record = context.outputs["manual"]["cached" if use_cache else "uncached"]
        assert len(record["steps"]) == 1
        assert record["finish_reason"] == "eos"


@pytest.mark.parametrize(
    "damage", ["right-padding", "hole", "nonbinary", "all-padding", "empty", "context"]
)
def test_invalid_input_policy_fails_before_forward(prepared_model, context, damage):
    model, _, inputs, runtime = prepared_model
    mask = inputs.attention_mask
    limit = 2048
    if damage == "right-padding":
        mask[0, -1] = 0
    elif damage == "hole":
        mask[0, 1] = 0
    elif damage == "nonbinary":
        mask[0, 1] = 2
    elif damage == "all-padding":
        mask.zero_()
    elif damage == "empty":
        inputs = {name: value[:, :0] for name, value in inputs.items()}
    else:
        limit = inputs.input_ids.shape[1]
    calls = []
    handle = model.register_forward_pre_hook(lambda *args: calls.append(True))
    try:
        with pytest.raises(ValueError):
            manual_greedy(
                model,
                inputs,
                max_new_tokens=1,
                eos_token_id=None,
                use_cache=True,
                context_limit=limit,
                runtime=runtime,
                context=context,
            )
    finally:
        handle.remove()
    assert calls == []
    assert context.phases[-1].name == "cached.validate"
    assert context.phases[-1].status == "failed"


@pytest.mark.parametrize("damage", ["value-shape", "dtype", "missing-layer"])
def test_kv_observations_reject_damaged_real_cache(prepared_model, damage):
    model, _, inputs, runtime = prepared_model
    with runtime.torch.inference_mode():
        cache = model(**inputs, use_cache=True).past_key_values
    width = inputs.input_ids.shape[1]
    assert inspect_kv(cache, model.config, width, runtime)["sequence_tokens"] == width
    if damage == "value-shape":
        cache.layers[0].values = cache.layers[0].values[:, :, :-1, :]
    elif damage == "dtype":
        cache.layers[0].keys = cache.layers[0].keys.half()
    else:
        cache.layers.pop()
    with pytest.raises(ValueError):
        inspect_kv(cache, model.config, width, runtime)


@pytest.mark.parametrize("fault", ["error", "cancel", "nan", "kv-shape"])
def test_manual_failure_records_partial_steps_and_releases_model_and_cache(
    model_snapshot, config, monkeypatch, fault
):
    from helix.bench import decode

    original = decode.manual_greedy
    references = []
    forward_calls = []

    def interrupted(model, *args, **kwargs):
        references.append(weakref.ref(model))
        calls = 0

        def fail_second_forward(module, arguments, output):
            nonlocal calls
            calls += 1
            forward_calls.append(True)
            if output.past_key_values is not None:
                references.append(weakref.ref(output.past_key_values))
            if calls == 2:
                if fault == "error":
                    raise RuntimeError("injected manual decode failure")
                if fault == "cancel":
                    raise KeyboardInterrupt("injected manual decode cancellation")
                if fault == "nan":
                    output.logits.fill_(float("nan"))
                else:
                    output.past_key_values.layers[0].values = output.past_key_values.layers[
                        0
                    ].values[:, :, :-1, :]

        handle = model.register_forward_hook(fail_second_forward)
        try:
            return original(model, *args, **kwargs)
        finally:
            handle.remove()

    monkeypatch.setattr(decode, "manual_greedy", interrupted)
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        directory, summary = run_benchmark(config, DecodeCheck("cpu"))
        assert summary.status == ("cancelled" if fault == "cancel" else "failed")
        assert len(forward_calls) == 2
        row = read_jsonl(directory / "results.jsonl")[0][0]
        assert len(row["outputs"]["manual"]["cached"]["steps"]) == 1
        assert "uncached" not in row["outputs"]["manual"]
        assert "comparison" not in row["outputs"]
        assert row["phases"][-1]["status"] == summary.status
        assert inspect_run(directory)["integrity"] == "complete"
        assert references and all(reference() is None for reference in references)
    finally:
        if was_enabled:
            gc.enable()
        gc.collect()


def test_repeated_requests_start_with_fresh_kv_and_release_it(prepared_model, context):
    model, tokenizer, inputs, runtime = prepared_model
    cache_refs = []

    def observe_cache(module, args, output):
        cache_refs.append(weakref.ref(output.past_key_values))

    handle = model.register_forward_hook(observe_cache)
    outputs = []
    try:
        for _ in range(2):
            tokens, _ = manual_greedy(
                model,
                inputs,
                max_new_tokens=4,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
                context_limit=2048,
                runtime=runtime,
                context=context,
            )
            outputs.append(tokens)
            assert all(reference() is None for reference in cache_refs)
            assert (
                context.outputs["manual"]["cached"]["steps"][0]["kv"]["sequence_tokens"]
                == inputs.input_ids.shape[1]
            )
    finally:
        handle.remove()
    assert outputs[0] == outputs[1]
    assert len(cache_refs) == 8


@pytest.mark.parametrize("fault", ["exit-sync", "comparison", "comparison-shape"])
def test_completed_generation_failure_releases_tensors_without_gc(
    model_snapshot, config, monkeypatch, fault
):
    from transformers import AutoModelForCausalLM

    from helix.bench import decode
    from helix.bench.model import ModelSmoke

    load = AutoModelForCausalLM.from_pretrained
    references = []

    def observed_load(*args, **kwargs):
        model, info = load(*args, **kwargs)
        references.append(weakref.ref(model))

        def observe(module, arguments, output):
            if output.past_key_values is not None:
                references.append(weakref.ref(output.past_key_values))

        model.register_forward_hook(observe)
        return model, info

    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", observed_load)
    workload = ModelSmoke("cpu") if fault == "exit-sync" else DecodeCheck("cpu")
    sync_calls = 0
    if fault == "exit-sync":

        def synchronize():
            nonlocal sync_calls
            sync_calls += 1
            # Load and warmup complete; fail after real library generation returns.
            if sync_calls == 6:
                raise RuntimeError("injected generation exit synchronization failure")

        monkeypatch.setattr(workload.runtime, "synchronize", synchronize)
    else:
        original = decode.manual_greedy

        def mismatch(*args, **kwargs):
            tokens, logits = original(*args, **kwargs)
            if not kwargs["use_cache"]:
                logits[0] = (
                    logits[0].unsqueeze(0) if fault == "comparison-shape" else logits[0] + 0.5
                )
            references.append(weakref.ref(logits[0]))
            return tokens, logits

        monkeypatch.setattr(decode, "manual_greedy", mismatch)
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        directory, summary = run_benchmark(config, workload)
        assert summary.status == "failed"
        row = read_jsonl(directory / "results.jsonl")[0][0]
        assert row["phases"][-1]["name"] == ("generate" if fault == "exit-sync" else "compare")
        assert row["phases"][-1]["status"] == "failed"
        if fault == "exit-sync":
            assert sync_calls == 6
        else:
            assert (
                row["outputs"]["manual"]["uncached"]["generated_token_ids"]
                == row["outputs"]["library_token_ids"]
            )
            assert "comparison" not in row["outputs"]
        assert inspect_run(directory)["integrity"] == "complete"
        assert references and all(reference() is None for reference in references)
    finally:
        if was_enabled:
            gc.enable()
        gc.collect()
