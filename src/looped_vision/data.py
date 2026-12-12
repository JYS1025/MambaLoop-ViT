"""Single-image VQA JSONL and deterministic, explicitly synthetic smoke data."""

import hashlib
import json
import random
from pathlib import Path

import torch
from PIL import Image, ImageDraw


def read_examples(path):
    path = Path(path)
    examples = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if any(key not in item for key in ["id", "image", "question", "answer"]):
            raise ValueError("Each JSONL row needs id, image, question, answer")
        item["image"] = str((path.parent / item["image"]).resolve())
        if not Path(item["image"]).is_file():
            raise FileNotFoundError(item["image"])
        examples.append(item)
    if not examples:
        raise ValueError("Empty dataset")
    if len({item["id"] for item in examples}) != len(examples):
        raise ValueError("Duplicate example ids")
    return examples


def assert_disjoint(train, validation):
    if {x["id"] for x in train} & {x["id"] for x in validation}:
        raise ValueError("Train/validation id overlap")

    def hashes(items):
        return {hashlib.sha256(Path(item["image"]).read_bytes()).hexdigest() for item in items}

    if hashes(train) & hashes(validation):
        raise ValueError("Train/validation image-content overlap")


def make_synthetic_dataset(directory, resolution=256, train_size=8, validation_size=4, seed=42):
    """Color recognition only: validates the pipeline, not research performance."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    colors = [
        ("red", (220, 30, 30)),
        ("blue", (30, 60, 220)),
        ("green", (20, 170, 60)),
        ("yellow", (235, 205, 20)),
    ]
    for split, count, split_seed in [
        ("train", train_size, seed),
        ("validation", validation_size, seed + 10000),
    ]:
        rng = random.Random(split_seed)
        rows = []
        for index in range(count):
            color, rgb = colors[index % len(colors)]
            image = Image.new("RGB", (resolution, resolution), (245, 245, 245))
            size = rng.randint(resolution // 3, resolution // 2)
            left = rng.randint(resolution // 8, resolution - size - resolution // 8)
            top = rng.randint(resolution // 8, resolution - size - resolution // 8)
            ImageDraw.Draw(image).rectangle([left, top, left + size, top + size], fill=rgb)
            name = f"{split}_{index:04}.png"
            image.save(directory / name)
            rows.append(
                {
                    "id": f"synthetic-{split}-{index}",
                    "image": name,
                    "question": "What color is the square? Answer with one color word.",
                    "answer": color,
                    "source": "generated_synthetic_color_smoke",
                }
            )
        (directory / f"{split}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    train = read_examples(directory / "train.jsonl")
    validation = read_examples(directory / "validation.jsonl")
    assert_disjoint(train, validation)
    return train, validation


def answer_labels(input_ids, prompt_length, eos_token_id):
    """Supervise answer plus its first terminator, excluding template suffixes."""
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("Answer masking currently supports one example")
    labels = input_ids.clone()
    labels[:, :prompt_length] = -100
    ends = input_ids[0, prompt_length:].eq(eos_token_id).nonzero().flatten()
    if not len(ends):
        raise ValueError("Assistant completion is missing its answer terminator")
    stop = prompt_length + ends[0].item() + 1
    labels[:, stop:] = -100
    return labels


def prepare_vqa(processor, example, resolution, device, max_answer_tokens=32, max_text_tokens=256):
    with Image.open(example["image"]) as source:
        image = source.convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [{"type": "image", "image": image}, {"type": "text", "text": example["question"]}],
        }
    ]
    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    full = processor.apply_chat_template(
        messages + [{"role": "assistant", "content": [{"type": "text", "text": example["answer"]}]}],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    image_options = {"size": {"shortest_edge": 32 * 32, "longest_edge": resolution**2}}
    full_batch = processor(text=[full], images=[image], return_tensors="pt", **image_options)
    # Process the image once. Expand the question-only tokenizer's single image
    # placeholder to the actual patch-token count, then prove it is the exact
    # prefix. Generation inputs never contain the assistant answer.
    prompt_ids = processor.tokenizer(prompt, return_tensors="pt")["input_ids"]
    image_mask = prompt_ids[0].eq(processor.image_token_id)
    image_tokens = int(full_batch["input_ids"].eq(processor.image_token_id).sum())
    if int(image_mask.sum()) != 1 or image_tokens < 1:
        raise ValueError("Exactly one image placeholder is required")
    repeats = torch.ones_like(prompt_ids[0])
    repeats[image_mask] = image_tokens
    prompt_ids = prompt_ids[0].repeat_interleave(repeats).unsqueeze(0)
    prompt_length = prompt_ids.shape[1]
    if not torch.equal(full_batch["input_ids"][:, :prompt_length], prompt_ids):
        raise ValueError("Chat template does not produce an exact prompt token prefix")
    prompt_batch = {
        key: value[:, :prompt_length]
        if key in {"input_ids", "attention_mask", "mm_token_type_ids", "token_type_ids"}
        else value
        for key, value in full_batch.items()
    }
    labels = answer_labels(full_batch["input_ids"], prompt_length, processor.tokenizer.eos_token_id)
    if labels.ne(-100).sum().item() > max_answer_tokens:
        raise ValueError("Answer exceeds configured token cap; no silent truncation")
    if labels.ne(-100).sum().item() == 0:
        raise ValueError("No supervised answer tokens")
    if full_batch["input_ids"].shape[1] - image_tokens > max_text_tokens:
        raise ValueError("Non-image token budget exceeded")
    if full_batch["image_grid_thw"].shape != (1, 3):
        raise ValueError("Training runner supports one still image per microbatch")
    full_batch["labels"] = labels
    full_batch = {k: v.to(device) for k, v in full_batch.items()}
    prompt_batch = {k: v.to(device) for k, v in prompt_batch.items()}
    return full_batch, prompt_batch
