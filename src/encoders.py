"""Sensor encoder (harnet10 from ssl-wearables, unchanged) and the projection heads.

harnet10 is ``sslearning.models.accNet.Resnet(epoch_len=10, resnet_version=1)``
from the vendored copy in third_party/ssl-wearables (see SOURCE.txt there).
Only its ``feature_extractor`` is used; the classifier that Resnet builds is
discarded. Measured on the vendored code (commit 150550e):

    input (B, 3, 300) -> layer1 (64, 150) -> layer2 (128, 75) -> layer3 (256, 15)
    -> layer4 (512, 3) -> layer5 (1024, 1) -> flatten -> (B, 1024)

Each layer is Conv(k=5) - 2 pre-activation ResBlocks (none in layer5) - BN -
ReLU - anti-aliased Downsample (blur filter, then stride 2, 2, 5, 5, 3). Convs
use circular padding and no bias. 21 conv layers, 10,457,408 parameters.
The last Downsample (factor 3, triangle filter) reduces the 3 remaining time
steps to 1, so there is no separate global average pooling.

Heads (model_design.md, proposed): Linear - GELU - Linear, output L2-normalised.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
SSL_DIR = ROOT / "third_party" / "ssl-wearables"
PRETRAINED_CHECKPOINT = SSL_DIR / "model_check_point" / "mtl_best.mdl"
PRETRAINED_SHA256 = "c64f9135d99e2dcdfc9ae7cc0672f2bcc438df9ceb8215665882f92cddd162a6"
SSL_COMMIT = "150550ea5d41800229c95e36f88f5bf0d2e7cf04"

INPUT_SHAPE = (3, 300)
FEATURE_DIM = 1024
N_ENCODER_PARAMS = 10_457_408
TEXT_DIM = 768
SHARED_DIM = 256


def _resnet_class():
    """The vendored Resnet class (imported from third_party/ssl-wearables)."""
    if not (SSL_DIR / "sslearning" / "models" / "accNet.py").exists():
        raise FileNotFoundError(
            f"ssl-wearables not found in {SSL_DIR}; clone it there "
            "(git clone https://github.com/OxWearables/ssl-wearables third_party/ssl-wearables)"
        )
    if str(SSL_DIR) not in sys.path:
        sys.path.insert(0, str(SSL_DIR))
    from sslearning.models.accNet import Resnet  # noqa: E402

    return Resnet


class HarNet10Encoder(nn.Module):
    """harnet10 feature extractor: (B, 3, 300) float32 -> (B, 1024)."""

    def __init__(self) -> None:
        super().__init__()
        resnet = _resnet_class()(output_size=2, is_eva=True, resnet_version=1, epoch_len=10)
        self.feature_extractor = resnet.feature_extractor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3 or tuple(x.shape[1:]) != INPUT_SHAPE:
            raise ValueError(f"expected input (B, 3, 300), got {tuple(x.shape)}")
        return self.feature_extractor(x).flatten(1)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_pretrained_state(checkpoint: str | Path = PRETRAINED_CHECKPOINT,
                          expected_sha256: str = PRETRAINED_SHA256) -> dict[str, torch.Tensor]:
    """feature_extractor weights of the UK Biobank checkpoint, keys without the
    'module.' prefix of distributed training. Refuses a file with another hash."""
    actual = file_sha256(checkpoint)
    if actual != expected_sha256:
        raise ValueError(f"{checkpoint} has sha256 {actual}, expected {expected_sha256}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    out = {}
    for key, value in state.items():
        name = key[len("module."):] if key.startswith("module.") else key
        if name.startswith("feature_extractor."):
            out[name] = value
    return out


def load_harnet10(pretrained: bool = False, seed: int | None = None) -> HarNet10Encoder:
    """harnet10 encoder.

    Args:
        pretrained: load the UK Biobank self-supervised weights (reference arm
            only). Every key of the feature extractor must be present.
        seed: if given, the random initialisation uses this seed without
            changing the global torch random state.
    """
    if seed is None:
        model = HarNet10Encoder()
    else:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = HarNet10Encoder()
    if pretrained:
        model.load_state_dict(load_pretrained_state(), strict=True)
    return model


class ProjectionHead(nn.Module):
    """Linear(in, hidden) - GELU - Linear(hidden, out), output scaled to length 1."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int = SHARED_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


def sensor_head(out_dim: int = SHARED_DIM) -> ProjectionHead:
    return ProjectionHead(FEATURE_DIM, FEATURE_DIM, out_dim)


def text_head(out_dim: int = SHARED_DIM) -> ProjectionHead:
    return ProjectionHead(TEXT_DIM, TEXT_DIM, out_dim)


def n_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def default_device() -> torch.device:
    """cuda, else Apple GPU (mps), else cpu."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
