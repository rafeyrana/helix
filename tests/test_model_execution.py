import gc
import os
import weakref
from pathlib import Path

import pytest

from helix.artifacts import read_jsonl
from helix.bench.base import WorkloadCase
from helix.bench.inspect import inspect_run
from helix.bench.model import PROMPT, ModelSmoke
from helix.bench.runner import run_benchmark
from helix.models import download_snapshot, reference_profile, verify_snapshot

pytestmark = [pytest.mark.model, pytest.mark.tensor]


@pytest.fixture
def model_snapshot(monkeypatch):
    cache = os.environ.get("HELIX_TEST_MODEL_CACHE")
    if cache is None:
        pytest.skip("Set HELIX_TEST_MODEL_CACHE to a prepared pinned checkpoint cache")
    # An explicitly requested integration run must fail on missing dependencies/weights.
    monkeypatch.setenv("HELIX_MODEL_CACHE", cache)
    monkeypatch.setenv("HELIX_MODEL_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    profile = reference_profile()
    snapshot = download_snapshot(profile, Path(cache), offline=True)
    verify_snapshot(profile, snapshot)
    return snapshot


@pytest.mark.parametrize("allowance", [1, 16, 0, 17, True])
def test_real_generation_output_limits_and_eos(model_snapshot, config, allowance):
    workload = ModelSmoke("cpu")
    workload.cases = lambda _: iter(
        [WorkloadCase(0, {"prompt": PROMPT, "max_new_tokens": allowance})]
    )
    config.settings.benchmark.cases = 1
    directory, summary = run_benchmark(config, workload)
    row = read_jsonl(directory / "results.jsonl")[0][0]
    assert inspect_run(directory)["integrity"] == "complete"
    if type(allowance) is not int or allowance not in (1, 16):
        assert summary.status == "failed"
        assert row["phases"][-1]["name"] == "tokenize"
        assert "max_new_tokens" in summary.error.message
        assert "generated_token_ids" not in row["outputs"]
        return
    assert summary.status == "succeeded"
    output = row["outputs"]
    tokens = output["generated_token_ids"]
    assert tokens[0] == output["warmup_first_token_id"]
    if allowance == 1:
        assert len(tokens) == 1
        assert output["finish_reason"] == "length"
    else:
        # This pinned prompt/checkpoint completes naturally before the allowance.
        assert 1 < len(tokens) < allowance
        assert tokens[-1] == output["generation"]["eos_token_id"]
        assert output["finish_reason"] == "eos"


@pytest.mark.parametrize("excess", [0, 1])
def test_real_template_context_boundary(model_snapshot, config, excess):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_snapshot, local_files_only=True)
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPT}], tokenize=False, add_generation_prompt=True
    )
    count = len(tokenizer(text, add_special_tokens=False).input_ids)
    workload = ModelSmoke("cpu")
    # A smaller valid policy isolates the exact templated-token arithmetic.
    workload.profile = workload.profile.model_copy(update={"context_limit": count + 1 - excess})
    workload.cases = lambda _: iter([WorkloadCase(0, {"prompt": PROMPT, "max_new_tokens": 1})])
    config.settings.benchmark.cases = 1
    directory, summary = run_benchmark(config, workload)
    row = read_jsonl(directory / "results.jsonl")[0][0]
    assert summary.status == ("failed" if excess else "succeeded")
    assert inspect_run(directory)["integrity"] == "complete"
    if excess:
        assert "Templated prompt" in summary.error.message
        assert row["phases"][-1]["name"] == "tokenize"
    else:
        assert len(row["outputs"]["input_token_ids"]) == count
        assert len(row["outputs"]["generated_token_ids"]) == 1


@pytest.mark.parametrize("stage", ["load", "warmup", "generate"])
@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt])
def test_real_model_failure_releases_ownership(
    model_snapshot, config, monkeypatch, stage, error_type
):
    from transformers import AutoModelForCausalLM

    load = AutoModelForCausalLM.from_pretrained
    references = []

    def observed_load(*args, **kwargs):
        model, info = load(*args, **kwargs)
        references.append(weakref.ref(model))
        if stage == "load":
            raise error_type("injected load failure after real allocation")

        def interrupt(*args, **kwargs):
            raise error_type(f"injected {stage} failure")

        # Fault injection wraps a real loaded model; it is not a successful-execution oracle.
        setattr(model, "forward" if stage == "warmup" else "generate", interrupt)
        return model, info

    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", observed_load)
    directory, summary = run_benchmark(config, ModelSmoke("cpu"))
    status = "cancelled" if error_type is KeyboardInterrupt else "failed"
    assert summary.status == status
    assert summary.counts.attempted == 1
    row = read_jsonl(directory / "results.jsonl")[0][0]
    assert row["outputs"]["files_verified"]
    assert row["phases"][-1]["name"] == stage
    assert row["phases"][-1]["status"] == status
    assert "generated_token_ids" not in row["outputs"]
    assert inspect_run(directory)["integrity"] == "complete"
    gc.collect()
    assert len(references) == 1
    assert references[0]() is None


def test_offline_cache_miss_records_download_failure(model_snapshot, config, tmp_path):
    workload = ModelSmoke("cpu")
    workload.cache = tmp_path / "empty-cache"
    directory, summary = run_benchmark(config, workload)
    assert summary.status == "failed"
    row = read_jsonl(directory / "results.jsonl")[0][0]
    assert row["outputs"]["model"]["revision"] == reference_profile().revision
    assert [phase["name"] for phase in row["phases"]] == ["dependencies", "download"]
    assert row["phases"][-1]["status"] == "failed"
    assert "files_verified" not in row["outputs"]
    assert inspect_run(directory)["integrity"] == "complete"


@pytest.mark.parametrize("nonfinite", [float("nan"), float("inf")])
def test_generation_rejects_nonfinite_logits_after_first_token(
    model_snapshot, config, monkeypatch, nonfinite
):
    from transformers import AutoModelForCausalLM

    load = AutoModelForCausalLM.from_pretrained
    calls = 0

    def observed_load(*args, **kwargs):
        model, info = load(*args, **kwargs)

        def poison_decode(module, inputs, output):
            nonlocal calls
            calls += 1
            # Warmup and generation's prefill are valid; corrupt the next forward.
            if calls == 3:
                output.logits[0, -1, :].fill_(nonfinite)

        model.register_forward_hook(poison_decode)
        return model, info

    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", observed_load)
    directory, summary = run_benchmark(config, ModelSmoke("cpu"))
    assert calls >= 3
    assert summary.status == "failed"
    assert "Generation logits" in summary.error.message
    row = read_jsonl(directory / "results.jsonl")[0][0]
    assert "warmup_first_token_id" in row["outputs"]
    assert row["phases"][-1]["name"] == "generate"
    assert row["phases"][-1]["status"] == "failed"
    assert "generated_token_ids" not in row["outputs"]
    assert inspect_run(directory)["integrity"] == "complete"
