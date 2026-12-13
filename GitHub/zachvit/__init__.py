"""ZACH-ViT and hZACH-ViT for PyTorch."""
from .layers import EuclideanPrototypeHead, GeometricPrototypeHead
from .models import (
    HZACHViTKlein,
    HZACHViTPoincare,
    HZACHViTSpherical,
    ZACHViT,
    ZACHViTEuclidean,
    ZACHViTLinear,
    create_model,
    load_checkpoint,
)

__version__ = "2.0.1"
__author__ = "Athanasios Angelakis"
__email__ = "ath.angelakis@gmail.com"
__license__ = "Apache 2.0"

__all__ = [
    "run_zach_vit_time", "run_full_preprocessing_pipeline",
    "ZACHViT", "ZACHViTLinear", "ZACHViTEuclidean", "HZACHViTPoincare",
    "HZACHViTKlein", "HZACHViTSpherical", "GeometricPrototypeHead",
    "EuclideanPrototypeHead", "create_model", "load_checkpoint",
]

def run_zach_vit_time(*args, **kwargs):
    """Run the original TensorFlow trainer with the legacy extra installed."""
    from .model_utils import run_zach_vit_time as train
    return train(*args, **kwargs)


def run_full_preprocessing_pipeline(*args, **kwargs):
    """Run the original ultrasound pipeline with the legacy extra installed."""
    from .preprocessing_utils import run_full_preprocessing_pipeline as preprocess
    return preprocess(*args, **kwargs)
