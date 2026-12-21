"""Load the pinned ViT-B/16 age-group classifier using existing Torchvision.

The caller verifies the original single-file safetensors SHA before reading it.
Keys below map the author's ViT layout to Torchvision's equivalent backbone.
"""

import json
import struct
from functools import partial

import numpy as np
from PIL import Image


def load_age(root):
    import torch
    from torchvision.models import vit_b_16

    config = json.loads((root / "config.json").read_text())
    path = root / "model.safetensors"
    with path.open("rb") as stream:
        size = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(size))

    def tensor(name):
        entry = header[name]
        start, end = entry["data_offsets"]
        shape = tuple(entry["shape"])
        if entry["dtype"] != "F32" or end - start != 4 * int(np.prod(shape)):
            raise ValueError(f"invalid tensor in pinned age model: {name}")
        return torch.from_numpy(
            np.memmap(path, dtype="<f4", mode="c", offset=8 + size + start, shape=shape)
        )

    model = vit_b_16(
        weights=None,
        num_classes=len(config["id2label"]),
        norm_layer=partial(torch.nn.LayerNorm, eps=config["layer_norm_eps"]),
    )
    state = {
        "class_token": tensor("vit.embeddings.cls_token"),
        "encoder.pos_embedding": tensor("vit.embeddings.position_embeddings"),
    }
    for suffix in ("weight", "bias"):
        for dst, src in (
            ("heads.head", "classifier"),
            ("conv_proj", "vit.embeddings.patch_embeddings.projection"),
            ("encoder.ln", "vit.layernorm"),
        ):
            state[f"{dst}.{suffix}"] = tensor(f"{src}.{suffix}")
        for index in range(config["num_hidden_layers"]):
            src = f"vit.encoder.layer.{index}."
            dst = f"encoder.layers.encoder_layer_{index}."
            for target, source in (
                ("ln_1", "layernorm_before"),
                ("ln_2", "layernorm_after"),
                ("self_attention.out_proj", "attention.output.dense"),
                ("mlp.0", "intermediate.dense"),
                ("mlp.3", "output.dense"),
            ):
                state[dst + target + "." + suffix] = tensor(src + source + "." + suffix)
            state[dst + "self_attention.in_proj_" + suffix] = torch.cat(
                [
                    tensor(src + "attention.attention." + key + "." + suffix)
                    for key in ("query", "key", "value")
                ]
            )
    model.load_state_dict(state, strict=True)
    return model, config["id2label"]


def age_input(image):
    import torch

    pixels = np.asarray(image.resize((224, 224), Image.Resampling.BILINEAR), dtype=np.float32)
    return torch.from_numpy(((pixels / 255 - 0.5) / 0.5).transpose(2, 0, 1).copy()).unsqueeze(0)


def child_fraction(label):
    """Fraction of integer ages under 18 in an inclusive model age group."""
    if label.endswith("+"):
        if int(label[:-1]) < 18:
            raise ValueError("open-ended group must start in adulthood")
        return 0.0
    first, _, last = label.partition("-")
    low, high = int(first), int(last or first)
    if low < 0 or high < low:
        raise ValueError("invalid age interval")
    return max(0, min(high + 1, 18) - low) / (high - low + 1)
