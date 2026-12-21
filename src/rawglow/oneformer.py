"""Offline OneFormer inference for the rich look, using the pinned ADE20K release."""

import hashlib
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

MODEL = "shi-labs/oneformer_ade20k_swin_tiny"
REVISION = "05f2812b1eccf9909b3897777450f8d68148cafc"
CLASS_REVISION = "4d683bd5bf84e9c8b5537dce306230bde409fe89"
DIRECTORY = "oneformer"
WEIGHTS = "pytorch_model.bin"
CLASSES = "ade20k_panoptic.json"
FILES = {
    "config.json": "091cbc7c980128ae63b2a15d882923f326f85926ef163adad00c24bd90228896",
    "preprocessor_config.json": "2c3c403d8414263e732996bb2ffeab80dd5ced0068ab11bfe5adf476ef75823c",
    "tokenizer_config.json": "64dd88e64d791e3be4d38be62d7e77e0a24df9e79205ac740af505aa2e94c367",
    "special_tokens_map.json": "c4864a9376a8401918425bed71fc14fc0e81f9b59ec45c1cf96cccb2df508eac",
    "merges.txt": "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
    "vocab.json": "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349",
    WEIGHTS: "909b07dbf4129c2bbb8df4498e35dcd46f305e3ec45329d3ff6d4f0360de27f3",
    CLASSES: "9d47d3bf5cedeefee0a41888b069bde254bf614f738ae43e4b423d1b2f321427",
}
LABELS = {0: "wall", 1: "building", 2: "sky", 4: "tree", 9: "grass", 12: "person"}


def model_record(root: Path, device: str) -> dict:
    for name, expected in FILES.items():
        path = root / name
        digest = hashlib.sha256()
        try:
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(4 << 20), b""):
                    digest.update(chunk)
        except OSError as exc:
            raise ValueError(f"OneFormer file unavailable: {path}. See README for the pinned model setup.") from exc
        if digest.hexdigest() != expected:
            raise ValueError(f"OneFormer file SHA-256 mismatch: {path}")
    return {"name": MODEL, "revision": REVISION, "class_revision": CLASS_REVISION,
            "sha256": FILES[WEIGHTS], "assets": dict(FILES), "device": device, "license": "MIT"}


class OneFormer:
    def __init__(self, root: Path, device: str):
        self.root = root
        self.device = device
        self.model = None

    def _load(self):
        import torch
        from transformers import (
            CLIPTokenizer,
            OneFormerForUniversalSegmentation,
            OneFormerImageProcessor,
            OneFormerProcessor,
        )

        device = torch.device(self.device)
        if device.type == "cuda" and (not torch.cuda.is_available() or device.index >= torch.cuda.device_count()):
            raise RuntimeError(f"OneFormer requires the selected GPU {device}")
        model_record(self.root, self.device)
        opts = {"local_files_only": True, "token": False}
        image_processor = OneFormerImageProcessor.from_pretrained(
            self.root, repo_path=str(self.root), class_info_file=CLASSES, **opts)
        tokenizer = CLIPTokenizer.from_pretrained(self.root, **opts)
        processor = OneFormerProcessor(image_processor=image_processor, tokenizer=tokenizer)
        model = OneFormerForUniversalSegmentation.from_pretrained(
            self.root, trust_remote_code=False, use_safetensors=False, weights_only=True,
            **opts).eval().float().to(device)
        if any(model.config.id2label[i].split(",")[0].strip() != label for i, label in LABELS.items()):
            raise ValueError("The pinned OneFormer checkpoint returned unexpected ADE20K classes")
        if {p.device for p in model.parameters()} != {device}:
            raise RuntimeError(f"OneFormer weights did not load on {device}")
        self.torch, self.torch_device, self.processor, self.model = torch, device, processor, model

    def __call__(self, rgb):
        started = perf_counter()
        try:
            if self.model is None:
                self._load()
            height, width = rgb.shape[:2]
            scale = min(1, 1024 / max(height, width))
            h, w = max(2, round(height * scale)), max(2, round(width * scale))
            image = np.rint(cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA) / 257).astype(np.uint8)
            inputs = self.processor(images=image, task_inputs=["semantic"], do_resize=False,
                                    input_data_format="channels_last", return_tensors="pt")
            if inputs["pixel_values"].shape[-2:] != (h, w):
                raise ValueError("OneFormer changed input geometry")
            inputs = {name: tensor.to(self.torch_device) for name, tensor in inputs.items()}
            with self.torch.inference_mode():
                out = self.model(**inputs, output_attentions=False, output_hidden_states=False)
                for logits in (out.class_queries_logits, out.masks_queries_logits):
                    if logits.device != self.torch_device or not self.torch.isfinite(logits).all().item():
                        raise ValueError("OneFormer produced invalid results or used the wrong device")
                labels = self.processor.post_process_semantic_segmentation(out, target_sizes=[(h, w)])[0]
                if labels.device != self.torch_device or labels.shape != (h, w):
                    raise ValueError("OneFormer changed output geometry or device")
                semantic = labels.cpu().numpy().astype(np.uint8)
        except Exception as exc:
            raise RuntimeError(f"OneFormer inference failed on {self.device}: {exc}. See README model setup.") from exc
        return semantic, {"model": MODEL, "revision": REVISION, "device": self.device,
                          "seconds": perf_counter() - started}
