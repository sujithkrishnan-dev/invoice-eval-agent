import pytest
from PIL import Image, ImageChops, ImageStat

from invoice_eval.degrade import ALL_DISTORTIONS, FAMILIES, Distortion, degrade_image
from invoice_eval.generator import generate_invoice
from invoice_eval.render import render_invoice


@pytest.fixture(scope="module")
def clean(tmp_path_factory):
    path = render_invoice(generate_invoice(1), tmp_path_factory.mktemp("c") / "c.png")
    return Image.open(path).convert("RGB")


def test_nine_distortions():
    assert len(ALL_DISTORTIONS) == 9 and len(FAMILIES) == 3


@pytest.mark.parametrize("d", ALL_DISTORTIONS, ids=lambda d: d.label)
def test_reproducible(clean, d):
    a, pa = degrade_image(clean, d, seed=5)
    b, pb = degrade_image(clean, d, seed=5)
    assert pa == pb and ImageChops.difference(a, b).getbbox() is None


@pytest.mark.parametrize("family", list(FAMILIES))
def test_damage_increases_with_level(clean, family):
    def damage(level):
        out, _ = degrade_image(clean, Distortion(family, level), seed=5)
        if out.size != clean.size:
            out = out.resize(clean.size)
        return sum(ImageStat.Stat(ImageChops.difference(clean, out)).mean)

    assert damage(1) < damage(2) < damage(3)


def test_params_recorded(clean):
    _, params = degrade_image(clean, Distortion("rotation_skew", 2), seed=1)
    assert abs(params["angle"]) == 5.0 and params["skew"] == 0.05


def test_invalid_distortion_rejected():
    with pytest.raises(ValueError):
        Distortion("sepia", 1)
    with pytest.raises(ValueError):
        Distortion("lowres", 4)
