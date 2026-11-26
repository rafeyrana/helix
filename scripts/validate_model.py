import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from _checks import run_json

import helix
from helix.artifacts import read_jsonl
from helix.bench.model import MAX_NEW_TOKENS
from helix.models import download_snapshot, model_cache, reference_profile, verify_snapshot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--installed", action="store_true")
    parser.add_argument(
        "--workload", choices=("model-smoke", "decode-check"), default="model-smoke"
    )
    args = parser.parse_args()
    package = Path(helix.__file__).resolve()
    if args.installed and not package.is_relative_to(Path(sys.prefix).resolve()):
        raise SystemExit("Model package validation requires an installed wheel")
    os.environ["HELIX_MODEL_CACHE"] = str(args.cache_dir.expanduser().resolve())
    cache = model_cache()
    profile = reference_profile()
    snapshot = download_snapshot(profile, cache, offline=False)
    verify_snapshot(profile, snapshot)
    model_config = json.loads((snapshot / "config.json").read_text())
    env = os.environ | {
        "HELIX_MODEL_CACHE": str(cache),
        "HELIX_MODEL_OFFLINE": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTORCH_ENABLE_MPS_FALLBACK": "0",
    }
    with tempfile.TemporaryDirectory(prefix="helix-model-install-") as temporary:
        cwd = Path(temporary)
        command = [sys.executable, "-m", "helix"]
        run = run_json(
            [
                *command,
                "bench",
                "run",
                args.workload,
                "--cases",
                "2",
                "--device",
                args.device,
                "--runs-dir",
                str(args.runs_dir.resolve()),
                "--json",
            ],
            cwd=cwd,
            env=env,
        )
        if run["device"]["resolved"] != args.device:
            raise SystemExit("Model validation selected a different device")
        inspection = run_json(
            [*command, "bench", "inspect", run["path"], "--json"], cwd=cwd, env=env
        )
    rows, diagnostics = read_jsonl(Path(run["path"]) / "results.jsonl")
    if diagnostics or len(rows) != 2:
        raise SystemExit("Expected two complete model result rows")
    for row in rows:
        output = row["outputs"]
        expected_phases = [
            "dependencies",
            "download",
            "verify",
            "load",
            "tokenize",
            "warmup",
            "generate",
        ]
        if args.workload == "decode-check":
            for mode in ("cached", "uncached"):
                expected_phases.append(f"{mode}.validate")
                for index in range(len(output["generated_token_ids"])):
                    expected_phases += [
                        f"{mode}.prefill" if index == 0 else f"{mode}.decode",
                        f"{mode}.observe",
                    ]
            expected_phases.append("compare")
        if [phase["name"] for phase in row["phases"]] != expected_phases:
            raise SystemExit("Missing preparation or generation evidence")
        if any(phase["status"] != "succeeded" for phase in row["phases"]):
            raise SystemExit("Model phase did not succeed")
        if (
            output["model"] != profile.model_dump(mode="json")
            or not output["files_verified"]
            or not output["offline"]
        ):
            raise SystemExit("Model identity or offline verification differs")
        tokens = output["generated_token_ids"]
        policy = output["generation"]
        if (
            policy["do_sample"] is not False
            or type(policy["num_beams"]) is not int
            or policy["num_beams"] != 1
            or policy["use_cache"] is not True
            or type(policy["max_new_tokens"]) is not int
            or policy["max_new_tokens"] != MAX_NEW_TOKENS
        ):
            raise SystemExit("Generation policy differs from bounded greedy cached decoding")
        if not tokens or tokens[0] != output["warmup_first_token_id"]:
            raise SystemExit("Generated first token differs from the direct forward oracle")
        if len(tokens) > output["generation"]["max_new_tokens"] or output["dtype"] != "float32":
            raise SystemExit("Generation violates the supported output/dtype profile")
        if args.workload == "decode-check":
            comparison = output["comparison"]
            if comparison["tokens_equal"] is not True or comparison["logits_close"] is not True:
                raise SystemExit("Manual decoding did not match the oracle")
            width = len(output["input_token_ids"])
            heads = model_config["num_key_value_heads"]
            head_dim = model_config["hidden_size"] // model_config["num_attention_heads"]
            layer_count = model_config["num_hidden_layers"]
            for mode in ("cached", "uncached"):
                manual = output["manual"][mode]
                if manual["generated_token_ids"] != tokens or len(manual["steps"]) != len(tokens):
                    raise SystemExit("Manual token/forward count differs from library generation")
                for index, step in enumerate(manual["steps"]):
                    expected_query = 1 if mode == "cached" and index else width + index
                    if (
                        step["query_tokens"] != expected_query
                        or step["attention_tokens"] != width + index
                    ):
                        raise SystemExit("Manual forward accounting differs")
                    if mode == "cached":
                        kv = step["kv"]
                        shape = [1, heads, width + index, head_dim]
                        if (
                            kv["sequence_tokens"] != width + index
                            or kv["logical_bytes"]
                            != 2 * layer_count * heads * (width + index) * head_dim * 4
                            or len(kv["layers"]) != layer_count
                            or any(
                                layer["key_shape"] != shape or layer["value_shape"] != shape
                                for layer in kv["layers"]
                            )
                        ):
                            raise SystemExit("Observed KV state violates GQA accounting")
                    elif step["kv"] is not None:
                        raise SystemExit("Uncached execution reported a KV cache")
    print(
        json.dumps({"package": str(package), "run": run, "inspection": inspection}, sort_keys=True)
    )


if __name__ == "__main__":
    main()
