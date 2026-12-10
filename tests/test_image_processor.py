"""Tests for Pillow safe image loading, auto-resizing, and 25MP decompression-bomb protection."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from src.image_processor import open_prepared_image
from src.models import MAX_IMAGE_PIXELS, ImageValidationError


def test_load_real_png_jpeg_webp(sample_png: Path, sample_jpeg: Path, sample_webp: Path) -> None:
    for path, expected_fmt in ((sample_png, "png"), (sample_jpeg, "jpeg"), (sample_webp, "webp")):
        with open_prepared_image(path, auto_preprocess=True) as prep:
            assert prep.fmt == expected_fmt
            assert prep.width > 0 and prep.height > 0
            assert prep.was_resized is False
            assert prep.ocr_image.mode == "L"


def test_oversized_resolution_auto_downscales_to_3500px(oversized_resolution_png: Path) -> None:
    with open_prepared_image(oversized_resolution_png, auto_preprocess=False) as prep:
        assert prep.was_resized is True
        assert max(prep.width, prep.height) == 3500
        assert prep.width == 3500
        assert prep.height < 800


def test_decompression_bomb_exceeding_25mp_blocked(sample_png: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert Image.MAX_IMAGE_PIXELS == MAX_IMAGE_PIXELS == 25_000_000

    class FakeBombImage:
        format = "PNG"
        size = (6000, 6000)  # 36MP > 25MP

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr("src.image_processor.Image.open", lambda _p: FakeBombImage())

    with pytest.raises(ImageValidationError) as exc_info:
        with open_prepared_image(sample_png):
            pass
    assert exc_info.value.code == "decompression_bomb"


def test_corrupt_and_empty_images_rejected_gracefully(corrupt_image: Path, empty_image: Path) -> None:
    with pytest.raises(ImageValidationError) as exc_corrupt:
        with open_prepared_image(corrupt_image):
            pass
    assert exc_corrupt.value.code == "corrupt_image"

    with pytest.raises(ImageValidationError) as exc_empty:
        with open_prepared_image(empty_image):
            pass
    assert exc_empty.value.code == "empty_image"
