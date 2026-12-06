"""Image distortions: three families x three severity levels, seeded.

Families:
  blur_lowlight  gaussian blur, dimmer image, speckle noise
  rotation_skew  rotation plus perspective skew
  lowres         downscale then upscale (tiny, soft text)
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PIL import Image, ImageEnhance, ImageFilter

LEVELS = (1, 2, 3)

Params = dict[str, float]
Family = Callable[[Image.Image, int, random.Random], tuple[Image.Image, Params]]


def _blur_lowlight(img: Image.Image, level: int, rng: random.Random):
    radius = (0.7, 1.1, 1.5)[level - 1]
    brightness = (0.78, 0.62, 0.5)[level - 1]
    noise = (0.04, 0.07, 0.10)[level - 1]
    out = img.filter(ImageFilter.GaussianBlur(radius))
    out = ImageEnhance.Brightness(out).enhance(brightness)
    grain = Image.frombytes("L", out.size, rng.randbytes(out.width * out.height)).convert("RGB")
    out = Image.blend(out, grain, noise)
    return out, {"blur_radius": radius, "brightness": brightness, "noise": noise}


def _rotation_skew(img: Image.Image, level: int, rng: random.Random):
    angle = (2.0, 5.0, 8.0)[level - 1] * rng.choice((-1, 1))
    skew = (0.02, 0.05, 0.08)[level - 1]
    out = img.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor="white")
    w, h = out.size
    coeffs = (1, 0, 0, 0, 1, 0, skew / w, skew / (2 * h))
    out = out.transform(out.size, Image.PERSPECTIVE, coeffs, Image.BICUBIC, fillcolor="white")
    return out, {"angle": angle, "skew": skew}


def _lowres(img: Image.Image, level: int, rng: random.Random):
    scale = (0.6, 0.45, 0.35)[level - 1]
    small = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))),
                       Image.BILINEAR)
    return small.resize(img.size, Image.BICUBIC), {"scale": scale}


FAMILIES: dict[str, Family] = {
    "blur_lowlight": _blur_lowlight,
    "rotation_skew": _rotation_skew,
    "lowres": _lowres,
}


@dataclass(frozen=True)
class Distortion:
    family: str
    level: int

    def __post_init__(self) -> None:
        if self.family not in FAMILIES:
            raise ValueError(f"Unknown distortion family: {self.family}")
        if self.level not in LEVELS:
            raise ValueError(f"Severity level must be one of {LEVELS}, got {self.level}")

    @property
    def label(self) -> str:
        return f"{self.family}:{self.level}"


ALL_DISTORTIONS: tuple[Distortion, ...] = tuple(
    Distortion(f, lvl) for f in FAMILIES for lvl in LEVELS
)


def degrade_image(img: Image.Image, distortion: Distortion, seed: int) -> tuple[Image.Image, Params]:
    """Apply one distortion. Same (image, distortion, seed) gives the same output."""
    rng = random.Random(f"{seed}:{distortion.family}")  # same sign/grain across levels
    return FAMILIES[distortion.family](img.convert("RGB"), distortion.level, rng)


def apply_distortion(src: Path, dst: Path, distortion: Distortion, seed: int) -> Params:
    """Degrade the image at src, save to dst, and return the exact parameters used."""
    out, params = degrade_image(Image.open(src), distortion, seed)
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.save(dst)
    return params
