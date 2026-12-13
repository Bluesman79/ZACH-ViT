"""PyTorch models for ZACH-ViT and its prototype variants."""

from collections.abc import Mapping
from pathlib import Path

import torch
from torch import nn

from .layers import EuclideanPrototypeHead, GeometricPrototypeHead, ZACHViTTorch


def _device(gpu):
    if gpu is None:
        return torch.device("cpu")
    if isinstance(gpu, bool) or not isinstance(gpu, int) or gpu < 0:
        raise ValueError("gpu must be None for CPU or a non-negative CUDA index.")
    if not torch.cuda.is_available() or gpu >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA device {gpu} is unavailable. Omit gpu to run on CPU.")
    return torch.device("cuda", gpu)


class ZACHViTLinear(ZACHViTTorch):
    """ZACH-ViT with a linear classification head."""

    def __init__(self, num_classes=2, *, gpu=None, **kwargs):
        with torch.device("cpu"):
            super().__init__(num_classes=num_classes, **kwargs)
        self.to(_device(gpu))


ZACHViT = ZACHViTLinear


class _PrototypeModel(nn.Module):
    def __init__(self, num_classes, **kwargs):
        super().__init__()
        self.num_classes = num_classes
        self.backbone = ZACHViTLinear(num_classes=num_classes, **kwargs)
        # Initialise in the original order so heads match seeded notebook runs.
        self.feature_dim = self.backbone.out.weight.shape[1]
        self.backbone.out = nn.Identity()

    def features(self, x):
        return self.backbone.features(x)


class ZACHViTEuclidean(_PrototypeModel):
    """ZACH-ViT with a Euclidean distance classifier."""

    def __init__(self, num_classes=2, *, gpu=None, **kwargs):
        super().__init__(num_classes, **kwargs)
        with torch.device("cpu"):
            self.euclid_head = EuclideanPrototypeHead(self.feature_dim, num_classes)
        self.to(_device(gpu))

    def forward(self, x):
        return self.euclid_head(self.features(x))


class _GeometricModel(_PrototypeModel):
    def __init__(
        self, num_classes=2, curvature=None, *, c=None, learnable_curvature=False,
        gpu=None, **kwargs,
    ):
        if curvature is not None and c is not None:
            raise ValueError("Supply only one of curvature and c.")
        if curvature is None:
            curvature = 1.0 if c is None else c
        super().__init__(num_classes, **kwargs)
        with torch.device("cpu"):
            self.hyper_head = GeometricPrototypeHead(
                self.feature_dim, num_classes, c=curvature, geometry=self.geometry,
                learnable_curvature=learnable_curvature,
            )
        self.to(_device(gpu))

    def forward(self, x):
        return self.hyper_head(self.features(x))


class HZACHViTPoincare(_GeometricModel):
    geometry = "poincare"


class HZACHViTKlein(_GeometricModel):
    geometry = "klein"


class HZACHViTSpherical(_GeometricModel):
    geometry = "spherical"


_MODELS = {
    "zachvit_linear": ZACHViTLinear,
    "zachvit_euclidean": ZACHViTEuclidean,
    "hzachvit_poincare": HZACHViTPoincare,
    "hzachvit_klein": HZACHViTKlein,
    "hzachvit_spherical": HZACHViTSpherical,
}
_ALIASES = {
    "zachvit": "zachvit_linear",
    "zach_linear": "zachvit_linear",
    "zach_euclideanproto": "zachvit_euclidean",
    "hzach_poincare": "hzachvit_poincare",
    "hzach_klein": "hzachvit_klein",
    "hzach_spherical": "hzachvit_spherical",
}


def create_model(
    model="ZACH-ViT", num_classes=2, *, geometry=None, curvature=None, gpu=None,
    name=None, **kwargs,
):
    """Build ZACH-ViT on CPU by default. For hZACH-ViT choose a geometry and c.

    The default hZACH-ViT head is Poincaré with fixed curvature magnitude 1.
    The name keyword and direct variant names are accepted for compatibility.
    """
    if name is not None:
        if model != "ZACH-ViT":
            raise ValueError("Supply just one model selector, model or name.")
        model = name
    key = model.lower().replace("é", "e").replace("-", "_").replace("zach_vit", "zachvit")
    key = _ALIASES.get(key, key)
    if key == "hzachvit":
        selected = "poincare" if geometry is None else geometry.lower().replace("é", "e")
        if selected not in ("poincare", "klein", "spherical"):
            raise ValueError("Choose geometry='poincare', 'klein' or 'spherical'.")
        key = f"hzachvit_{selected}"
    elif geometry is not None:
        raise ValueError("Use model='hZACH-ViT' with a geometry selector.")
    if key not in _MODELS:
        raise ValueError(f"Unknown model {model!r}. Choose ZACH-ViT, hZACH-ViT or one of {', '.join(_MODELS)}.")
    model_class = _MODELS[key]
    if issubclass(model_class, _GeometricModel):
        kwargs["curvature"] = curvature
    elif curvature is not None or "c" in kwargs or "learnable_curvature" in kwargs:
        raise ValueError("Curvature applies only to Poincaré, Klein and spherical models.")
    return model_class(num_classes=num_classes, gpu=gpu, **kwargs)


def load_checkpoint(model, checkpoint, *, map_location="cpu"):
    """Strictly load a state dictionary or a NeurReps model checkpoint."""
    state = checkpoint
    if isinstance(checkpoint, (str, Path)):
        state = torch.load(checkpoint, map_location=map_location, weights_only=True)
    if not isinstance(state, Mapping):
        raise TypeError("Expected a state dictionary or checkpoint path.")
    for key in ("state_dict", "model_state_dict", "model", "model_state"):
        if isinstance(state.get(key), Mapping):
            state = state[key]
            break
    state = dict(state)
    if state and all(k.startswith("module.") for k in state):
        state = {k.removeprefix("module."): value for k, value in state.items()}
    if isinstance(model, _PrototypeModel):
        # Original notebooks retained an unused linear classifier.
        state.pop("backbone.out.weight", None)
        state.pop("backbone.out.bias", None)
    model.load_state_dict(state, strict=True)
    return model
