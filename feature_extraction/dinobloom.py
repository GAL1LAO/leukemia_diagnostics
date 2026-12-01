"""Load DinoBloom (Koch et al., MICCAI 2024) as a frozen feature extractor.

Backends:

``zenodo`` (default)
    Original weights of the authors (Zenodo record 10908163, linked from
    github.com/marrlab/DinoBloom) loaded into the DINOv2 ViT from torch.hub.
    This mirrors ``get_dino_bloom`` in the official repository.
``hf``
    The same weights mirrored by the authors on Hugging Face
    (``MarrLab/DinoBloom``, files ``pytorch_model_<size>.bin``).
``timm``
    Community conversion on Hugging Face (``1aurent/*.dinobloom``). Same
    weights, simpler to load, but not published by the authors.
``random``
    Untrained ViT with the same shape. Only for smoke tests of the pipeline.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torchvision import transforms

ZENODO_URL = "https://zenodo.org/records/10908163/files/DinoBloom-{}.pth?download=1"

VARIANTS = {
    # size: (dinov2 hub name, timm name, embedding dim)
    "s": ("dinov2_vits14", "vit_small_patch14_224.dinobloom", 384),
    "b": ("dinov2_vitb14", "vit_base_patch14_224.dinobloom", 768),
    "l": ("dinov2_vitl14", "vit_large_patch14_224.dinobloom", 1024),
    "g": ("dinov2_vitg14", "vit_giant_patch14_224.dinobloom", 1536),
}

IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

CACHE_DIR = Path(torch.hub.get_dir()) / "dinobloom"


def preprocess() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def _download_zenodo(size: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"DinoBloom-{size.upper()}.pth"
    if not path.exists():
        url = ZENODO_URL.format(size.upper())
        print(f"downloading {url}")
        torch.hub.download_url_to_file(url, str(path))
    return path


def _download_hf(size: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download("MarrLab/DinoBloom", f"pytorch_model_{size}.bin"))


def _load_dinov2(size: str, weights: str | Path) -> nn.Module:
    """DINOv2 ViT from torch.hub with DinoBloom weights (as in the official code)."""
    hub_name, _, dim = VARIANTS[size]
    model = torch.hub.load(
        "facebookresearch/dinov2", hub_name, pretrained=False, trust_repo=True
    )
    checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
    state = checkpoint.get("teacher", checkpoint)
    # drop the self-supervised training heads, keep the backbone
    heads = ("dino_head", "ibot_head")
    state = {
        k.replace("backbone.", ""): v
        for k, v in state.items()
        if not any(h in k for h in heads)
    }
    # DinoBloom was trained on 224 px crops: 16 x 16 patches + 1 cls token
    model.pos_embed = nn.Parameter(torch.zeros(1, (IMAGE_SIZE // 14) ** 2 + 1, dim))
    model.load_state_dict(state, strict=True)
    return model


def _load_timm(size: str, pretrained: bool) -> nn.Module:
    import timm

    _, timm_name, _ = VARIANTS[size]
    if pretrained:
        return timm.create_model(f"hf-hub:1aurent/{timm_name}", pretrained=True)
    arch = timm_name.replace("_224.dinobloom", "_dinov2")
    return timm.create_model(arch, pretrained=False, img_size=IMAGE_SIZE, num_classes=0)


class DinoBloom(nn.Module):
    """Frozen DinoBloom returning one embedding per image.

    ``pooling="cls"`` returns the class token (dim D). ``"cls+mean"`` appends
    the mean of the patch tokens (dim 2D), which some MIL works found useful.
    """

    def __init__(
        self,
        size: str = "s",
        backend: str = "zenodo",
        pooling: str = "cls",
        weights: str | Path | None = None,
    ):
        super().__init__()
        if size not in VARIANTS:
            raise ValueError(f"size must be one of {list(VARIANTS)}")
        self.backend, self.pooling = backend, pooling
        if backend == "zenodo":
            self.model = _load_dinov2(size, weights or _download_zenodo(size))
        elif backend == "hf":
            self.model = _load_dinov2(size, weights or _download_hf(size))
        elif backend in ("timm", "random"):
            self.model = _load_timm(size, pretrained=backend == "timm")
        else:
            raise ValueError(f"unknown backend {backend!r}")
        self.dim = VARIANTS[size][2] * (2 if pooling == "cls+mean" else 1)
        self.model.eval().requires_grad_(False)

    @torch.inference_mode()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.backend in ("zenodo", "hf"):
            out = self.model.forward_features(x)
            cls, patches = out["x_norm_clstoken"], out["x_norm_patchtokens"]
        else:
            tokens = self.model.forward_features(x)
            prefix = getattr(self.model, "num_prefix_tokens", 1)
            cls, patches = tokens[:, 0], tokens[:, prefix:]
        if self.pooling == "cls":
            return cls
        return torch.cat([cls, patches.mean(1)], dim=1)


def best_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
