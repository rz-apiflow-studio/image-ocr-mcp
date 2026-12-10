"""Memory-safe Pillow image loader with 25MP decompression-bomb guard and auto-downscaling."""

from __future__ import annotations

import gc
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from PIL import Image, ImageOps, UnidentifiedImageError

from .models import (
    MAX_IMAGE_PIXELS,
    MAX_LONG_EDGE_PX,
    SUPPORTED_IMAGE_FORMATS,
    ImageValidationError,
)

# Enforce global 25MP decompression bomb cap
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


@dataclass
class PreparedImage:
    """Loaded and safely bounded Pillow image handles."""

    image: Image.Image
    ocr_image: Image.Image
    fmt: str
    width: int
    height: int
    was_resized: bool

    def close(self) -> None:
        try:
            if self.ocr_image is not self.image:
                self.ocr_image.close()
        except Exception:
            pass
        try:
            self.image.close()
        except Exception:
            pass
        gc.collect()


@contextmanager
def open_prepared_image(
    file_path: Path,
    *,
    auto_preprocess: bool = True,
    max_long_edge: int = MAX_LONG_EDGE_PX,
) -> Iterator[PreparedImage]:
    """Safely open, validate, EXIF-orient, downscale, and preprocess an image, closing handles on exit."""
    try:
        size = file_path.stat().st_size
    except OSError as exc:
        raise ImageValidationError(f"Cannot read image file: {exc}") from exc

    if size == 0:
        raise ImageValidationError("Image file is empty (0 bytes).", code="empty_image")

    img: Image.Image | None = None
    ocr_img: Image.Image | None = None
    try:
        with Image.open(file_path) as raw:
            fmt = (raw.format or "").upper()
            if fmt not in SUPPORTED_IMAGE_FORMATS:
                raise ImageValidationError(
                    f"Unsupported image format '{fmt or 'unknown'}'. Supported: PNG, JPEG, WebP, BMP, TIFF, GIF.",
                    code="unsupported_format",
                )

            # Check pixel count explicitly before decoding full pixel buffer
            w, h = raw.size
            if w <= 0 or h <= 0:
                raise ImageValidationError("Image has invalid dimensions.", code="invalid_image")
            if w * h > MAX_IMAGE_PIXELS:
                raise ImageValidationError(
                    f"Image pixel count ({w}x{h} = {w * h:,} px) exceeds 25MP safety limit.",
                    code="decompression_bomb",
                )

            raw.load()
            img = ImageOps.exif_transpose(raw)
            if img.mode not in ("RGB", "L"):
                converted = img.convert("RGB")
                if img is not raw:
                    img.close()
                img = converted

        was_resized = False
        cur_w, cur_h = img.size
        long_edge = max(cur_w, cur_h)
        if long_edge > max_long_edge:
            scale = max_long_edge / float(long_edge)
            new_size = (max(1, int(round(cur_w * scale))), max(1, int(round(cur_h * scale))))
            resized = img.resize(new_size, Image.Resampling.LANCZOS)
            img.close()
            img = resized
            was_resized = True

        if auto_preprocess:
            gray = ImageOps.grayscale(img)
            ocr_img = ImageOps.autocontrast(gray)
            gray.close()
        else:
            ocr_img = img

        prepared = PreparedImage(
            image=img,
            ocr_image=ocr_img,
            fmt=fmt.lower(),
            width=img.size[0],
            height=img.size[1],
            was_resized=was_resized,
        )
        yield prepared
    except Image.DecompressionBombError as exc:
        raise ImageValidationError(
            f"Image rejected by 25MP decompression-bomb guard: {exc}",
            code="decompression_bomb",
        ) from exc
    except UnidentifiedImageError as exc:
        raise ImageValidationError(
            f"Corrupted or unrecognized image file: {exc}",
            code="corrupt_image",
        ) from exc
    except ImageValidationError:
        raise
    except Exception as exc:
        raise ImageValidationError(f"Failed to decode image: {exc}", code="corrupt_image") from exc
    finally:
        if ocr_img is not None and ocr_img is not img:
            try:
                ocr_img.close()
            except Exception:
                pass
        if img is not None:
            try:
                img.close()
            except Exception:
                pass
        gc.collect()
