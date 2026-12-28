import builtins
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
from pydantic import ValidationError

from nl2pettachainer.benchmarks import transformers_backend as provider
from nl2pettachainer.benchmarks.inference import Chat, FakeBackend, Generation, invoke


def config(**overrides):
    values = dict(model="example/model", revision="a" * 40, device="cpu", precision="float32")
    return provider.TransformersConfig(**(values | overrides))


@pytest.fixture
def libraries(monkeypatch):
    torch, hf, accelerate = MagicMock(), MagicMock(), MagicMock()
    torch.__version__ = hf.__version__ = accelerate.__version__ = "mock"
    tokenizer = hf.AutoTokenizer.from_pretrained.return_value
    tokenizer.get_chat_template.return_value = "{{ enable_thinking }}"
    tokenizer.apply_chat_template.side_effect = lambda *a, **kw: str(kw["enable_thinking"])
    model = hf.AutoModelForCausalLM.from_pretrained.return_value
    model.config._commit_hash = "a" * 40
    model.training = model.is_quantized = False
    model.parameters.return_value = [SimpleNamespace(dtype=torch.float32, device="cpu")]
    model.hf_device_map = {"": "cpu"}
    model.generation_config.eos_token_id = [91, 92]
    model.get_input_embeddings.return_value.weight.device = "cpu"
    tokenizer.return_value.to.return_value = {"input_ids": SimpleNamespace(shape=(1, 6))}
    monkeypatch.setattr(provider, "_libraries", lambda: (torch, hf, accelerate))
    return torch, hf, model, tokenizer


@pytest.mark.parametrize("thinking", [False, True])
def test_template_generation_and_new_tokens_only(libraries, thinking):
    torch, hf, model, tokenizer = libraries
    backend = provider.TransformersBackend(config(thinking=thinking))
    metadata = backend.initialize()
    assert metadata["device_map"] == {"": "cpu"}
    for loader in (hf.AutoTokenizer, hf.AutoModelForCausalLM):
        args, kwargs = loader.from_pretrained.call_args
        assert args == ("example/model",)
        assert kwargs["revision"] == "a" * 40
        assert kwargs["trust_remote_code"] is False
    kwargs = hf.AutoModelForCausalLM.from_pretrained.call_args.kwargs
    assert kwargs["torch_dtype"] == torch.float32
    assert kwargs["device_map"] == {"": "cpu"}
    model.eval.assert_called_once()
    sequences = model.generate.return_value
    sequences.__getitem__.return_value.tolist.return_value = [12, 92]
    tokenizer.decode.return_value = " True"
    chat = Chat("System", "Question")
    settings = Generation(seed=123, max_new_tokens=2)
    result = invoke(backend, chat, settings)
    assert result.error is None
    tokenizer.apply_chat_template.assert_called_with(
        chat.messages(), tokenize=False, add_generation_prompt=True, enable_thinking=thinking
    )
    tokenizer.assert_called_once_with(str(thinking), add_special_tokens=False, return_tensors="pt")
    tokenizer.return_value.to.assert_called_once_with("cpu")
    torch.manual_seed.assert_called_once_with(123)
    torch.inference_mode.return_value.__enter__.assert_called_once()
    options = model.generate.call_args.kwargs
    assert set(options) == set(settings.model_dump(exclude={"seed"})) | {
        "input_ids", "return_dict_in_generate"
    }
    assert options["temperature"] == 0.7 and options["top_p"] == 0.8
    assert options["min_p"] == 0 and options["top_k"] == 20 and options["do_sample"]
    sequences.__getitem__.assert_called_once_with((0, slice(6, None)))
    tokenizer.decode.assert_called_once_with(
        [12], skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    assert result.completion.model_dump() == {
        "raw": " True", "input_tokens": 6, "output_tokens": 2, "finish_reason": "eos"
    }
    assert result.seconds >= 0


def test_length_limit_preserves_thinking_tags(libraries):
    _, _, model, tokenizer = libraries
    backend = provider.TransformersBackend(config())
    backend.initialize()
    model.generate.return_value.__getitem__.return_value.tolist.return_value = [7]
    tokenizer.decode.return_value = "<think>"
    result = backend.generate(Chat("sys", "user"), Generation(max_new_tokens=1))
    assert result.raw == "<think>" and result.finish_reason == "length"


def test_reject_ignored_thinking_argument(libraries):
    _, hf, _, tokenizer = libraries
    tokenizer.apply_chat_template.side_effect = None
    tokenizer.apply_chat_template.return_value = "unaffected"
    with pytest.raises(RuntimeError, match="enable_thinking"):
        provider.TransformersBackend(config()).initialize()
    hf.AutoModelForCausalLM.from_pretrained.assert_not_called()


@pytest.mark.parametrize("mode", ["quantized", "precision", "placement", "training"])
def test_refuse_incompatible_model(libraries, mode):
    torch, _, model, _ = libraries
    if mode == "quantized":
        model.is_quantized = True
    elif mode == "precision":
        model.parameters.return_value[0].dtype = torch.float16
    elif mode == "placement":
        model.parameters.return_value[0].device = "meta"
    else:
        model.training = True
    with pytest.raises(RuntimeError):
        provider.TransformersBackend(config()).initialize()


def test_no_low_precision_or_single_gpu_fallback(libraries):
    torch, _, _, _ = libraries
    torch.cuda.device_count.return_value = 1
    with pytest.raises(RuntimeError, match="two visible"):
        provider.TransformersBackend(config(device="balanced")).initialize()
    torch.cuda.device.return_value = nullcontext()
    torch.cuda.is_bf16_supported.return_value = False
    with pytest.raises(RuntimeError, match="native BF16"):
        provider.TransformersBackend(config(device="cuda:0", precision="bfloat16")).initialize()
    torch.cuda.is_bf16_supported.assert_called_once_with(including_emulation=False)


def test_dependencies_are_optional_until_requested(monkeypatch):
    importer = builtins.__import__

    def block(name, *args, **kwargs):
        if name in ("torch", "transformers", "accelerate"):
            raise ImportError(name)
        return importer(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block)
    assert FakeBackend().generate(Chat("s", "u"), Generation()).raw == "Unknown"
    with pytest.raises(RuntimeError, match="requires torch"):
        provider.TransformersBackend(config()).initialize()


def test_backend_error_is_timed_and_never_retried():
    backend = Mock()
    backend.generate.side_effect = RuntimeError("out of memory")
    result = invoke(backend, Chat("s", "u"), Generation())
    assert result.error.type == "RuntimeError"
    assert result.error.message == "out of memory"
    assert result.seconds >= 0 and result.completion is None
    backend.generate.assert_called_once()


def test_require_revision_pin_and_finite_settings():
    with pytest.raises(ValidationError):
        config(revision="main")
    with pytest.raises(ValidationError):
        Generation(top_p=float("nan"))


def test_balanced_gpu_placement_and_embedding_device(libraries):
    torch, hf, model, tokenizer = libraries
    torch.cuda.device_count.return_value = 2
    model.parameters.return_value = [
        SimpleNamespace(dtype=torch.float16, device=f"cuda:{i}") for i in range(2)
    ]
    model.hf_device_map = {"embed": 1, "head": 0}
    model.get_input_embeddings.return_value.weight.device = "cuda:1"
    backend = provider.TransformersBackend(config(device="balanced", precision="float16"))
    runtime = backend.initialize()
    assert runtime["device_map"] == {"embed": "1", "head": "0"}
    assert hf.AutoModelForCausalLM.from_pretrained.call_args.kwargs["device_map"] == "balanced"
    model.generate.return_value.__getitem__.return_value.tolist.return_value = [91]
    tokenizer.decode.return_value = ""
    backend.generate(Chat("s", "u"), Generation())
    tokenizer.return_value.to.assert_called_once_with("cuda:1")


def test_model_revision_must_match(libraries):
    _, _, model, _ = libraries
    model.config._commit_hash = "b" * 40
    with pytest.raises(RuntimeError, match="revision"):
        provider.TransformersBackend(config()).initialize()
