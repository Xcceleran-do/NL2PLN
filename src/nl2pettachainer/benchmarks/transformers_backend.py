"""Optional local causal language model provider for single-conversation generation."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

from pydantic import Field

from .inference import Chat, Completion, Generation, Settings


class TransformersConfig(Settings):
    model: str = Field(min_length=1)
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    device: str = Field(pattern=r"^(cpu|cuda:[0-9]+|balanced)$")
    precision: Literal["float16", "bfloat16", "float32"]
    thinking: bool | None = False


def _libraries():
    try:
        import accelerate
        import torch
        import transformers
    except ImportError as exc:
        raise RuntimeError("Transformers inference requires torch, transformers and accelerate") from exc
    return torch, transformers, accelerate


def _hardware(torch, config: TransformersConfig) -> list[dict]:
    if config.device == "cpu":
        return []
    count = torch.cuda.device_count()
    if config.device == "balanced":
        if count < 2:
            raise RuntimeError("balanced placement requires at least two visible CUDA GPUs")
        indices = range(count)
    else:
        index = int(config.device.split(":")[1])
        if index >= count:
            raise RuntimeError(f"requested {config.device} is unavailable")
        indices = [index]
    devices = []
    for index in indices:
        with torch.cuda.device(index):
            if config.precision == "bfloat16" and not torch.cuda.is_bf16_supported(
                including_emulation=False
            ):
                raise RuntimeError(f"cuda:{index} lacks native BF16 support")
            props = torch.cuda.get_device_properties(index)
            devices.append({"index": index, "name": props.name, "memory_bytes": props.total_memory})
    return devices


class TransformersBackend:
    name = "transformers"
    synthetic = False

    def __init__(self, config: TransformersConfig):
        self.config = config

    def _render(self, chat: Chat, thinking: bool | None) -> str:
        options = {} if thinking is None else {"enable_thinking": thinking}
        return self.tokenizer.apply_chat_template(
            chat.messages(), tokenize=False, add_generation_prompt=True, **options
        )

    def initialize(self) -> dict:
        torch, hf, accelerate = _libraries()
        self.torch = torch
        config = self.config
        if Path(config.model).exists():
            raise ValueError("expected a pinned Hub model ID, not a local model directory")
        devices = _hardware(torch, config)
        loader = {"revision": config.revision, "trust_remote_code": False}
        self.tokenizer = hf.AutoTokenizer.from_pretrained(config.model, **loader)
        template = self.tokenizer.get_chat_template()
        if config.thinking is not None:
            # Templates can silently ignore extra keyword arguments.
            probe = Chat("Answer briefly.", "Hello")
            if self._render(probe, True) == self._render(probe, False):
                raise RuntimeError("chat template does not distinguish enable_thinking modes")

        dtype = getattr(torch, config.precision)
        placement = "balanced" if config.device == "balanced" else {"": config.device}
        self.model = hf.AutoModelForCausalLM.from_pretrained(
            config.model, **loader, torch_dtype=dtype, device_map=placement, use_safetensors=True
        )
        self.model.eval()
        resolved = getattr(self.model.config, "_commit_hash", None)
        if resolved != config.revision:
            raise RuntimeError("loaded model revision could not be verified")
        if self.model.training or getattr(self.model, "is_quantized", False):
            raise RuntimeError("expected an unquantized model in evaluation mode")
        parameters = list(self.model.parameters())
        if any(p.dtype != dtype for p in parameters):
            raise RuntimeError("loaded model precision differs from requested precision")
        actual = {str(p.device) for p in parameters}
        if config.device == "balanced":
            allowed = {f"cuda:{gpu['index']}" for gpu in devices}
            if len(actual) < 2 or not actual <= allowed:
                raise RuntimeError(f"unexpected device placement or offload: {sorted(actual)}")
        elif actual != {config.device}:
            raise RuntimeError(f"unexpected device placement: {sorted(actual)}")

        eos = self.model.generation_config.eos_token_id
        if eos is None:
            raise RuntimeError("model generation configuration lacks EOS token IDs")
        self.eos = [eos] if isinstance(eos, int) else list(eos)
        return {
            "resolved_revision": resolved,
            "torch": str(torch.__version__),
            "transformers": hf.__version__,
            "accelerate": accelerate.__version__,
            "cuda": torch.version.cuda,
            "gpus": devices,
            "device_map": {k: str(v) for k, v in self.model.hf_device_map.items()},
            "template_sha256": hashlib.sha256(template.encode()).hexdigest(),
            "eos_ids": self.eos,
        }

    def generate(self, chat: Chat, settings: Generation) -> Completion:
        text = self._render(chat, self.config.thinking)
        inputs = self.tokenizer(text, add_special_tokens=False, return_tensors="pt")
        inputs = inputs.to(self.model.get_input_embeddings().weight.device)
        count = inputs["input_ids"].shape[-1]
        options = settings.model_dump(exclude={"seed"})
        # Single-threaded runs reset the RNG for each manifest position.
        self.torch.manual_seed(settings.seed)
        with self.torch.inference_mode():
            sequences = self.model.generate(**inputs, **options, return_dict_in_generate=False)
            tokens = sequences[0, count:].tolist()
        # Keep all generated tokens except the terminating EOS visible to the parser.
        if tokens and tokens[-1] in self.eos:
            reason = "eos"
            content = tokens[:-1]
        else:
            reason = "length" if len(tokens) >= settings.max_new_tokens else "other"
            content = tokens
        raw = self.tokenizer.decode(
            content, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        return Completion(
            raw=raw, input_tokens=count, output_tokens=len(tokens), finish_reason=reason
        )
