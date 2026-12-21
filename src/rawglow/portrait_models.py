"""Offline SegFace and age-group inference. Models load on the first detected face."""

import hashlib
import importlib
import json
import math
import subprocess
import sys
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

SEGFACE_REV = "9416628e7b5a3e4b9a1068b8467bdc0cf0be7a7d"
AGE_REV = "ad35933da48272de7295530766f3d6c56702eba8"
FILES = {
    "model_299.pt": "3cd535bfcfab4e5c67b7df7015370c2b18cb9a4044ecb00c7c1fa8555558c507",
    "age/model.safetensors": "4ce822b91f33fbf51b75c71d447d6fa3eace831fb056c511b719e79bd117f097",
    "age/config.json": "289798cae95d170600f7fab1f1563a1928633b9aebf2246885cb4f9a60482ce2",
    "age/preprocessor_config.json": "a34861a24e781942424ad790b82bc99348404a2e64ea882de88c40905851698d",
}


def check_assets(root):
    for name, expected in FILES.items():
        digest = hashlib.sha256()
        with (root / name).open("rb") as handle:
            for chunk in iter(lambda: handle.read(4 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"portrait model digest mismatch: {name}")
    source = (root / "SegFace").resolve()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(source), *args], text=True).strip()

    if git("rev-parse", "HEAD") != SEGFACE_REV or git("status", "--porcelain", "--", "network"):
        raise ValueError("SegFace requires the documented unmodified official network source")
    return source


class PortraitModels:
    def __init__(self, root, device):
        source = check_assets(Path(root))
        import torch
        import torchvision

        from .portrait_age import child_fraction, load_age

        self.device = torch.device(device)
        sys.path.insert(0, str(source))
        try:
            implementation = importlib.import_module("network.models.segface_celeb")
            if not Path(implementation.__file__).resolve().is_relative_to(source):
                raise RuntimeError("another package shadows the supplied SegFace source")
            with patch.object(
                implementation,
                "convnext_base",
                lambda **kwargs: torchvision.models.convnext_base(weights=None),
            ):
                parser = implementation.SegFaceCeleb(512, "convnext_base")
        finally:
            sys.path.remove(str(source))
        # This exact checkpoint stores the 463 contiguous float32 backbone tensors
        # first, in state_dict order (verified against state_dict_backbone).
        # Read just these tensor bytes, without deserializing optimizer/pickle data.
        state = parser.state_dict()
        layout = [(name, list(t.shape)) for name, t in state.items()]
        signature = hashlib.sha256(json.dumps(layout, separators=(",", ":")).encode()).hexdigest()
        if signature != "ffde5ee58c53787eedc8904d8e59ee48f8ee3d49d575b1f22a9fd737f5ae27ad":
            raise ValueError("SegFace architecture differs from the pinned official tensor layout")
        with zipfile.ZipFile(root / "model_299.pt") as archive, torch.no_grad():
            for index, tensor in enumerate(state.values()):
                raw = archive.read(f"model_299/data/{index}")
                values = np.frombuffer(raw, dtype="<f4").reshape(tuple(tensor.shape))
                tensor.copy_(torch.from_numpy(values.copy()))
        self.parser = parser.eval().to(self.device)
        model, groups = load_age(root / "age")
        self.child_weights = torch.tensor(
            [child_fraction(groups[str(i)]) for i in range(len(groups))], device=self.device
        )
        self.age = model.eval().to(self.device)

    def analyse(self, rgb, face):
        import torch
        from torch.nn import functional as F

        x, y, w, h = (float(face[k]) for k in ("x", "y", "w", "h"))
        side = math.ceil(1.5 * max(w, h))
        left, top = math.floor(x + (w - side) / 2), math.floor(y + (h - side) / 2)
        height, width = rgb.shape[:2]
        x0, y0, x1, y1 = max(0, left), max(0, top), min(width, left + side), min(height, top + side)
        crop = (rgb[y0:y1, x0:x1] >> 8).astype(np.uint8)
        crop = np.pad(
            crop, ((y0 - top, top + side - y1), (x0 - left, left + side - x1), (0, 0)), mode="edge"
        )
        image = Image.fromarray(crop)
        sample = (
            np.asarray(image.resize((512, 512), Image.Resampling.BICUBIC), dtype=np.float32) / 255
        )
        tensor = torch.from_numpy(sample.transpose(2, 0, 1).copy()).unsqueeze(0).to(self.device)
        mean = tensor.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = tensor.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        with torch.inference_mode():
            logits = self.parser(
                (tensor - mean) / std, {}, torch.zeros(1, device=self.device, dtype=torch.long)
            )
            probs = F.interpolate(
                logits, size=(512, 512), mode="bilinear", align_corners=False
            ).softmax(1)
            from .portrait_age import age_input

            age_logits = self.age(age_input(image).to(self.device))
            if probs.device != tensor.device or age_logits.device != tensor.device:
                raise RuntimeError("portrait model output on unexpected device")
            if not torch.isfinite(probs).all() or not torch.isfinite(age_logits).all():
                raise ValueError("non-finite portrait model output")
            self.model_devices = {"segface": str(probs.device), "age": str(age_logits.device)}
            child_probability = age_logits.softmax(1)[0] @ self.child_weights
            skin = probs[0, 2].cpu().numpy()
            hard = ((probs[0].argmax(0) == 2) & (probs[0, 2] >= 0.65)).cpu().numpy()
        return (
            (x0, y0, x1, y1),
            (x0 - left, y0 - top, side),
            skin,
            hard,
            child_probability.item() > 0.5,
        )
