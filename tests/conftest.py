"""Pytest fixtures generating real Pillow test images."""

from __future__ import annotations

import base64
from pathlib import Path

import pytest
from PIL import Image, ImageDraw


@pytest.fixture
def sample_png(tmp_path: Path) -> Path:
    path = tmp_path / "sample.png"
    img = Image.new("RGB", (600, 200), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 580, 180], outline=(0, 0, 0), width=2)
    draw.text((40, 80), "ACME COFFEE RECEIPT TOTAL $12.50", fill=(0, 0, 0))
    img.save(str(path), format="PNG")
    img.close()
    return path


@pytest.fixture
def sample_jpeg(tmp_path: Path) -> Path:
    path = tmp_path / "photo.jpg"
    img = Image.new("RGB", (400, 300), color=(245, 245, 245))
    img.save(str(path), format="JPEG")
    img.close()
    return path


@pytest.fixture
def sample_webp(tmp_path: Path) -> Path:
    path = tmp_path / "banner.webp"
    img = Image.new("RGB", (320, 160), color=(230, 240, 255))
    img.save(str(path), format="WEBP")
    img.close()
    return path


@pytest.fixture
def oversized_resolution_png(tmp_path: Path) -> Path:
    """Image with long edge > 3500px (4200x800 = 3.36MP, under 25MP bomb cap)."""
    path = tmp_path / "wide.png"
    img = Image.new("RGB", (4200, 800), color=(255, 255, 255))
    img.save(str(path), format="PNG")
    img.close()
    return path


@pytest.fixture
def corrupt_image(tmp_path: Path) -> Path:
    path = tmp_path / "corrupt.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\nCORRUPTED_GARBAGE_BYTES_00112233")
    return path


@pytest.fixture
def empty_image(tmp_path: Path) -> Path:
    path = tmp_path / "empty.png"
    path.write_bytes(b"")
    return path


def to_base64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")
