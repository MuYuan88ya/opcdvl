from __future__ import annotations

from copy import deepcopy
import re
from typing import Any


LETTER_PATTERN = re.compile(r"\b([A-Z])\b")
BOXED_PATTERN = re.compile(r"\\boxed\s*\{\s*([A-Z])\s*\}")
ANSWER_TAG_PATTERN = re.compile(r"<answer>\s*([A-Z])\s*</answer>", re.IGNORECASE)


def _to_python_list(value: Any) -> Any:
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes, bytearray)):
        return value.tolist()
    return value


def _iter_content_items(messages: list[dict[str, Any]]):
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if isinstance(item, dict):
                yield item


def _replace_image_payload(item: dict[str, Any], image_payload: Any) -> None:
    item.pop("bytes", None)
    item.pop("image", None)
    item.pop("path", None)

    if isinstance(image_payload, dict):
        payload = dict(image_payload)
        payload.pop("type", None)
        item.update(payload)
        if "image" not in item and "path" in item:
            item["image"] = item["path"]
    else:
        item["image"] = image_payload
        if isinstance(image_payload, str):
            item["path"] = image_payload


def build_crop_messages_from_raw_prompt(raw_prompt: Any, crop_image: Any) -> list[dict[str, Any]]:
    raw_prompt = _to_python_list(raw_prompt)
    if not isinstance(raw_prompt, list) or not raw_prompt:
        raise ValueError("raw_prompt must be a non-empty list of chat messages.")

    crop_image = _to_python_list(crop_image)
    if isinstance(crop_image, (list, tuple)):
        crop_payloads = list(crop_image)
    else:
        crop_payloads = [crop_image]

    if not crop_payloads or any(payload is None or payload == "" for payload in crop_payloads):
        raise ValueError("crop_image must be provided for crop privileged mode.")

    messages = deepcopy(raw_prompt)
    image_count = 0
    for item in _iter_content_items(messages):
        if item.get("type") != "image":
            continue
        payload_index = min(image_count, len(crop_payloads) - 1)
        _replace_image_payload(item, crop_payloads[payload_index])
        image_count += 1

    if image_count == 0:
        raise ValueError("Crop privileged mode requires at least one image placeholder in raw_prompt.")
    if len(crop_payloads) not in {1, image_count}:
        raise ValueError(
            f"crop_image must provide either one payload or one payload per image placeholder, got {len(crop_payloads)} for {image_count} placeholders."
        )
    return messages


def build_system_prompt_messages_from_raw_prompt(raw_prompt: Any, system_text: str) -> list[dict[str, Any]]:
    raw_prompt = _to_python_list(raw_prompt)
    if not isinstance(raw_prompt, list) or not raw_prompt:
        raise ValueError("raw_prompt must be a non-empty list of chat messages.")
    if not isinstance(system_text, str) or not system_text.strip():
        raise ValueError("system_text must be a non-empty string.")

    messages = deepcopy(raw_prompt)
    messages.insert(0, {"role": "system", "content": system_text})
    return messages


def extract_choice(solution_str: str) -> str | None:
    if not isinstance(solution_str, str):
        return None

    upper = solution_str.upper()
    for pattern in (ANSWER_TAG_PATTERN, BOXED_PATTERN):
        matches = pattern.findall(upper)
        if matches:
            return matches[-1]

    letter_matches = LETTER_PATTERN.findall(upper)
    if letter_matches:
        return letter_matches[-1]
    return None


def extract_ground_truth(data_item: Any) -> Any:
    non_tensor_batch = getattr(data_item, "non_tensor_batch", None)
    if isinstance(non_tensor_batch, dict):
        reward_model = non_tensor_batch.get("reward_model")
        if isinstance(reward_model, dict) and "ground_truth" in reward_model:
            return reward_model.get("ground_truth")
        if "answer" in non_tensor_batch:
            return non_tensor_batch.get("answer")
    return None


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None = None,
    **_: Any,
) -> dict[str, Any]:
    del data_source
    del extra_info

    pred = extract_choice(solution_str)
    gold = str(ground_truth).strip().upper()
    correct = pred == gold
    return {
        "score": 1.0 if correct else 0.0,
        "acc": 1.0 if correct else 0.0,
        "pred": pred or "[INVALID]",
    }
