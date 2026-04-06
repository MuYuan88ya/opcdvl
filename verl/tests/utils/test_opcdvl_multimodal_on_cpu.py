from __future__ import annotations

import sys
import types

import datasets
import torch
from omegaconf import OmegaConf


def _install_test_stubs():
    if "ray" not in sys.modules:
        ray_module = types.ModuleType("ray")

        def remote(*args, **kwargs):
            del args
            del kwargs

            def decorator(fn):
                return fn

            return decorator

        ray_module.remote = remote
        ray_module.get = lambda value: value
        ray_module.put = lambda value: value
        sys.modules["ray"] = ray_module

    if "tensordict" not in sys.modules:
        tensordict_module = types.ModuleType("tensordict")

        class TensorDict(dict):
            pass

        tensordict_module.TensorDict = TensorDict
        sys.modules["tensordict"] = tensordict_module

    if "transformers" not in sys.modules:
        transformers_module = types.ModuleType("transformers")

        class PreTrainedTokenizerBase:
            pass

        class PreTrainedTokenizer:
            pass

        class ProcessorMixin:
            pass

        transformers_module.PreTrainedTokenizerBase = PreTrainedTokenizerBase
        transformers_module.PreTrainedTokenizer = PreTrainedTokenizer
        transformers_module.ProcessorMixin = ProcessorMixin
        sys.modules["transformers"] = transformers_module

    if "verl.utils.model" not in sys.modules:
        model_module = types.ModuleType("verl.utils.model")

        def compute_position_id_with_mask(mask):
            return torch.clamp(torch.cumsum(mask, dim=-1) - 1, min=0)

        model_module.compute_position_id_with_mask = compute_position_id_with_mask
        sys.modules["verl.utils.model"] = model_module

    if "qwen_vl_utils" not in sys.modules:
        qwen_vl_utils = types.ModuleType("qwen_vl_utils")
        qwen_vl_utils.fetch_image = lambda image: image.get("image", image) if isinstance(image, dict) else image
        qwen_vl_utils.fetch_video = lambda video: video
        sys.modules["qwen_vl_utils"] = qwen_vl_utils

    if "torchvision" not in sys.modules:
        torchvision_module = types.ModuleType("torchvision")
        transforms_module = types.ModuleType("torchvision.transforms")

        class Compose:
            def __init__(self, steps):
                self.steps = steps

            def __call__(self, value):
                for step in self.steps:
                    value = step(value)
                return value

        class ToTensor:
            def __call__(self, value):
                return value

        class Normalize:
            def __init__(self, mean, std):
                self.mean = mean
                self.std = std

            def __call__(self, value):
                return value

        transforms_module.Compose = Compose
        transforms_module.ToTensor = ToTensor
        transforms_module.Normalize = Normalize
        torchvision_module.transforms = transforms_module
        sys.modules["torchvision"] = torchvision_module
        sys.modules["torchvision.transforms"] = transforms_module


_install_test_stubs()

from verl.utils.dataset.rl_dataset import RLHFDataset
from verl.utils.opcdvl_multimodal import build_crop_messages_from_raw_prompt, build_system_prompt_messages_from_raw_prompt


class DummyTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def _render_messages(self, messages):
        rendered = []
        for message in messages:
            content = message["content"]
            if isinstance(content, list):
                parts = []
                for item in content:
                    if item["type"] == "text":
                        parts.append(item["text"])
                    elif item["type"] == "image":
                        parts.append("<image>")
                    elif item["type"] == "video":
                        parts.append("<video>")
                content = "".join(parts)
            rendered.append(f"{message.get('role', 'user')}:{content}")
        rendered.append("assistant:")
        return "\n".join(rendered)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=True):
        del add_generation_prompt
        del enable_thinking
        text = self._render_messages(messages)
        if tokenize:
            return self.encode(text, add_special_tokens=False)
        return text

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return list(range(1, len(text) + 1))

    def __call__(self, text, return_tensors="pt", add_special_tokens=False):
        del return_tensors
        del add_special_tokens
        if isinstance(text, list):
            text = text[0]
        ids = torch.arange(1, len(text) + 1, dtype=torch.long).unsqueeze(0)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


class DummyImageProcessor:
    pass


class DummyProcessor:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.image_processor = DummyImageProcessor()

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
        return self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=add_generation_prompt,
            tokenize=tokenize,
        )

    def __call__(self, text, images=None, videos=None, return_tensors="pt"):
        del videos
        del return_tensors
        if isinstance(text, list):
            text = text[0]
        ids = torch.arange(1, len(text) + 1, dtype=torch.long).unsqueeze(0)
        output = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        if images:
            output["pixel_values"] = torch.ones((len(images), 1), dtype=torch.float32)
        return output


def _write_dataset(tmp_path, rows):
    path = tmp_path / "dataset.parquet"
    datasets.Dataset.from_list(rows).to_parquet(str(path))
    return str(path)


def test_prompt_rebuild_helpers_only_change_expected_fields():
    raw_prompt = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Question "},
                {"type": "image", "image": "student.png", "path": "student.png"},
                {"type": "text", "text": " then "},
                {"type": "image", "image": "student-2.png", "path": "student-2.png"},
                {"type": "text", "text": " choose the answer."},
            ],
        }
    ]

    crop_messages = build_crop_messages_from_raw_prompt(raw_prompt, ["crop.png", "crop-2.png"])
    assert crop_messages[0]["content"][0]["text"] == "Question "
    assert crop_messages[0]["content"][1]["image"] == "crop.png"
    assert crop_messages[0]["content"][2]["text"] == " then "
    assert crop_messages[0]["content"][3]["image"] == "crop-2.png"
    assert crop_messages[0]["content"][4]["text"] == " choose the answer."

    system_messages = build_system_prompt_messages_from_raw_prompt(raw_prompt, "Use privileged context.")
    assert system_messages[0] == {"role": "system", "content": "Use privileged context."}
    assert system_messages[1]["content"][1]["image"] == "student.png"


def test_multimodal_dataset_preserves_payloads_and_retokenizes(monkeypatch, tmp_path):
    import verl.utils.dataset.vision_utils as vision_utils

    monkeypatch.setattr(vision_utils, "process_image", lambda image: image)

    rows = [
        {
            "prompt": [{"role": "user", "content": "Look at <image> and answer."}],
            "images": ["student.png"],
            "crop_images": ["crop.png"],
            "reward_model": {"style": "rule", "ground_truth": "A"},
            "data_source": "dummy_vqa",
        }
    ]
    parquet_path = _write_dataset(tmp_path, rows)

    tokenizer = DummyTokenizer()
    processor = DummyProcessor(tokenizer)
    config = OmegaConf.create(
        {
            "prompt_key": "prompt",
            "image_key": "images",
            "max_prompt_length": 256,
            "max_response_length": 32,
            "truncation": "right",
            "filter_overlong_prompts": False,
        }
    )

    dataset = RLHFDataset(parquet_path, tokenizer=tokenizer, processor=processor, config=config)
    item = dataset[0]

    assert item["raw_prompt"][0]["content"][1]["image"] == "student.png"
    assert item["multi_modal_data"]["image"] == ["student.png"]

    retokenized = dataset.re_tokenize(item["raw_prompt"])
    assert retokenized["multi_modal_data"]["image"] == ["student.png"]
    assert "pixel_values" in retokenized["multi_modal_inputs"]

    crop_prompt = build_crop_messages_from_raw_prompt(item["raw_prompt"], item["crop_images"])
    crop_retokenized = dataset.re_tokenize(crop_prompt)
    assert crop_retokenized["multi_modal_data"]["image"] == ["crop.png"]


def test_text_only_retokenize_stays_text_only(tmp_path):
    rows = [
        {
            "prompt": [{"role": "user", "content": "Solve the problem."}],
            "reward_model": {"style": "rule", "ground_truth": "A"},
            "data_source": "dummy_text",
        }
    ]
    parquet_path = _write_dataset(tmp_path, rows)

    tokenizer = DummyTokenizer()
    config = OmegaConf.create(
        {
            "prompt_key": "prompt",
            "max_prompt_length": 128,
            "max_response_length": 32,
            "truncation": "right",
            "filter_overlong_prompts": False,
        }
    )

    dataset = RLHFDataset(parquet_path, tokenizer=tokenizer, processor=None, config=config)
    item = dataset[0]
    retokenized = dataset.re_tokenize(item["raw_prompt"])

    assert "multi_modal_inputs" not in retokenized
    assert "multi_modal_data" not in retokenized
