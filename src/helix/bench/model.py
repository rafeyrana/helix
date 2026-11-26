import os

from helix.bench.base import CaseContext, WorkloadCase
from helix.config import BenchmarkConfig
from helix.devices import tensor_runtime
from helix.models import download_snapshot, model_cache, reference_profile, verify_snapshot
from helix.schemas import DeviceChoice, WorkloadInfo

PROMPT = "What is the capital of France? Answer in one short sentence."
MAX_NEW_TOKENS = 16


class ModelSmoke:
    info = WorkloadInfo(name="model-smoke", version="1", kind="model_validation")

    def __init__(self, device: DeviceChoice):
        self.profile = reference_profile()
        self.cache = model_cache()
        offline = os.environ.get("HELIX_MODEL_OFFLINE", "0")
        if offline not in ("0", "1"):
            raise ValueError("HELIX_MODEL_OFFLINE must be 0 or 1")
        self.offline = offline == "1"
        self.runtime = tensor_runtime(device)
        self.device = self.runtime.info
        if self.device.resolved == "mps" and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") not in (
            None,
            "0",
        ):
            raise ValueError("Model validation requires PYTORCH_ENABLE_MPS_FALLBACK=0")

    def cases(self, config: BenchmarkConfig):
        for index in range(config.cases):
            yield WorkloadCase(index, {"prompt": PROMPT, "max_new_tokens": MAX_NEW_TOKENS})

    def execute(self, case: WorkloadCase, context: CaseContext) -> dict:
        profile = self.profile
        context.outputs.update(
            {
                "model": profile.model_dump(mode="json"),
                "dtype": "float32",
                "attention_implementation": "eager",
                "offline": self.offline,
                "cache_directory": str(self.cache),
                "preparation_scope": "fresh_model_per_case_filesystem_cache_not_reset",
            }
        )
        with context.phase("dependencies"):
            try:
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError as error:
                raise RuntimeError(
                    "Model dependencies are missing; run setup_environment.sh cpu --models"
                ) from error
        with context.phase("download"):
            snapshot = download_snapshot(profile, self.cache, offline=self.offline)
        with context.phase("verify"):
            verify_snapshot(profile, snapshot)
        context.outputs["files_verified"] = True
        torch = self.runtime.torch
        model = None
        tokenizer = None
        inputs = None
        warmup = None
        try:
            with context.phase(
                "load", synchronize=self.runtime.synchronize, clock_kind=self.device.timing_mode
            ):
                tokenizer = AutoTokenizer.from_pretrained(
                    snapshot, local_files_only=True, trust_remote_code=False
                )
                model, loading = AutoModelForCausalLM.from_pretrained(
                    snapshot,
                    local_files_only=True,
                    trust_remote_code=False,
                    use_safetensors=True,
                    dtype=torch.float32,
                    attn_implementation="eager",
                    output_loading_info=True,
                )
                if any(
                    loading.get(key)
                    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
                ):
                    raise ValueError(f"Checkpoint did not load completely: {loading}")
                model = model.to(self.runtime.device).eval()
                if any(
                    p.device.type != self.device.resolved or p.dtype != torch.float32
                    for p in model.parameters()
                ):
                    raise RuntimeError(
                        "Model parameters do not match requested device/float32 policy"
                    )
            context.outputs["parameters_loaded"] = sum(p.numel() for p in model.parameters())
            with context.phase("tokenize"):
                text = tokenizer.apply_chat_template(
                    [{"role": "user", "content": case.payload["prompt"]}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(
                    self.runtime.device
                )
                prompt_tokens = inputs.input_ids.shape[1]
                limit = case.payload["max_new_tokens"]
                if type(limit) is not int or not 1 <= limit <= MAX_NEW_TOKENS:
                    raise ValueError(f"max_new_tokens must be between 1 and {MAX_NEW_TOKENS}")
                if prompt_tokens < 1 or prompt_tokens + limit > profile.context_limit:
                    raise ValueError(
                        "Templated prompt plus output allowance exceeds the model profile"
                    )
                if any(value.device.type != self.device.resolved for value in inputs.values()):
                    raise RuntimeError("Tokenized inputs are on a different device")
            context.outputs["input_token_ids"] = inputs.input_ids[0].tolist()
            context.outputs["generation"] = {
                "do_sample": False,
                "num_beams": 1,
                "max_new_tokens": limit,
                "use_cache": True,
                "eos_token_id": tokenizer.eos_token_id,
                "pad_token_id": tokenizer.pad_token_id,
            }
            with torch.inference_mode():
                with context.phase(
                    "warmup",
                    synchronize=self.runtime.synchronize,
                    clock_kind=self.device.timing_mode,
                ):
                    warmup = model(**inputs, use_cache=True)
                    if warmup.logits.device.type != self.device.resolved or not bool(
                        torch.isfinite(warmup.logits).all().item()
                    ):
                        raise RuntimeError("Warmup logits are non-finite or on a different device")
                    first_token = int(warmup.logits[0, -1].argmax().item())
                context.outputs["warmup_first_token_id"] = first_token
                warmup = None
                return self.generate(model, tokenizer, inputs, context, first_token)
        finally:
            # Drop owned references, including a warmup KV cache, on failure too.
            model = tokenizer = inputs = warmup = None

    def generate(self, model, tokenizer, inputs, context, first_token):
        torch = self.runtime.torch
        prompt_tokens = inputs.input_ids.shape[1]
        limit = context.outputs["generation"]["max_new_tokens"]
        with context.phase(
            "generate",
            synchronize=self.runtime.synchronize,
            clock_kind=self.device.timing_mode,
        ):
            generated = model.generate(
                **inputs,
                **context.outputs["generation"],
                return_dict_in_generate=True,
                output_logits=True,
            )
            if generated.sequences.device.type != self.device.resolved:
                raise RuntimeError("Generated tokens are on a different device")
            tokens = generated.sequences[0, prompt_tokens:].tolist()
            if len(generated.logits) != len(tokens) or any(
                logits.device.type != self.device.resolved
                or not bool(torch.isfinite(logits).all().item())
                for logits in generated.logits
            ):
                raise RuntimeError("Generation logits are missing, non-finite or misplaced")
            if not 1 <= len(tokens) <= limit or tokens[0] != first_token:
                raise RuntimeError("Generation violates length or first-token oracle")
            if len(tokens) < limit and tokens[-1] != tokenizer.eos_token_id:
                raise RuntimeError("Generation stopped before its limit without EOS")
        return {
            "generated_token_ids": tokens,
            "text": tokenizer.decode(tokens, skip_special_tokens=True),
            "tensor_device": str(generated.sequences.device),
            "finish_reason": "eos" if tokens[-1] == tokenizer.eos_token_id else "length",
        }
