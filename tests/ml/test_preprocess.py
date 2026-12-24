"""Tests for DigitVision image preprocessing utilities."""

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw, ImageOps

from digitvision.ml.config import (
    DIGIT_SIZE,
    IMAGE_SIZE,
    INPUT_SHAPE,
)
from digitvision.ml.dataset import NormalizationStats
from digitvision.ml.preprocess import (
    center_digit,
    convert_to_grayscale,
    create_transform,
    crop_digit,
    ensure_white_foreground,
    prepare_image,
    preprocess_image,
    resize_digit,
)

# Grayscale conversion


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
def test_convert_to_grayscale(mode: str) -> None:
    """Verify that supported image modes become grayscale."""
    image = Image.new(mode, (100, 80), color="white")

    result = convert_to_grayscale(image)

    assert result.mode == "L"
    assert result.size == image.size


def test_grayscale_image_preserves_pixels() -> None:
    """Ensure grayscale conversion preserves grayscale pixel values."""
    image = Image.new("L", (20, 20), color=128)

    result = convert_to_grayscale(image)

    assert np.array_equal(
        np.asarray(result),
        np.asarray(image),
    )


def test_transparent_background_conversion() -> None:
    """Composite transparent pixels onto a white background."""
    image = Image.new(
        "RGBA",
        (20, 20),
        color=(0, 0, 0, 0),
    )

    image.putpixel((10, 10), (0, 0, 0, 255))

    result = convert_to_grayscale(image)

    assert result.mode == "L"
    assert result.getpixel((0, 0)) == 255
    assert result.getpixel((10, 10)) == 0


# Foreground inversion


def test_invert_black_digit_on_white_background(
    sample_image: Image.Image,
) -> None:
    """Convert a black digit into a white foreground."""
    result = ensure_white_foreground(sample_image)

    assert result.getpixel((0, 0)) == 0
    assert result.getpixel((100, 40)) == 255


def test_preserve_white_digit_on_black_background(
    sample_image: Image.Image,
) -> None:
    """Avoid inverting an already correctly oriented image."""
    image = ImageOps.invert(sample_image)

    result = ensure_white_foreground(image)

    assert np.array_equal(
        np.asarray(result),
        np.asarray(image),
    )


# Digit cropping


def test_crop_digit_removes_background() -> None:
    """Verify that cropping removes unnecessary background."""
    image = Image.new("L", (100, 100), color=0)

    draw = ImageDraw.Draw(image)
    draw.rectangle(
        (30, 20, 69, 79),
        fill=255,
    )

    result = crop_digit(image)

    assert result.size == (40, 60)
    assert result.getbbox() == (0, 0, 40, 60)


def test_crop_digit_ignores_low_intensity_noise() -> None:
    """Ignore pixels below the foreground threshold."""
    image = Image.new("L", (100, 100), color=0)

    draw = ImageDraw.Draw(image)
    draw.rectangle(
        (30, 20, 69, 79),
        fill=255,
    )

    image.putpixel((5, 5), 10)

    result = crop_digit(image, threshold=20)

    assert result.size == (40, 60)


def test_crop_digit_rejects_empty_image() -> None:
    """Reject images containing no foreground pixels."""
    image = Image.new("L", (100, 100), color=0)

    with pytest.raises(ValueError, match="No digit detected"):
        crop_digit(image)


@pytest.mark.parametrize("threshold", [-1, 255, 256])
def test_crop_digit_rejects_invalid_threshold(
    threshold: int,
) -> None:
    """Reject thresholds outside the supported range."""
    image = Image.new("L", (20, 20), color=255)

    with pytest.raises(ValueError, match="threshold"):
        crop_digit(image, threshold=threshold)


# Digit resizing


@pytest.mark.parametrize(
    ("original_size", "expected_size"),
    [
        ((40, 80), (10, 20)),
        ((80, 40), (20, 10)),
        ((40, 40), (20, 20)),
        ((10, 10), (20, 20)),
        ((1, 100), (1, 20)),
        ((100, 1), (20, 1)),
    ],
)
def test_resize_digit_preserves_aspect_ratio(
    original_size: tuple[int, int],
    expected_size: tuple[int, int],
) -> None:
    """Resize proportionally while retaining non-zero dimensions."""
    image = Image.new("L", original_size, color=255)

    result = resize_digit(image, digit_size=20)

    assert result.size == expected_size
    assert max(result.size) == 20
    assert min(result.size) >= 1


def test_resize_digit_custom_size() -> None:
    """Support configurable target digit dimensions."""
    image = Image.new("L", (40, 80), color=255)

    result = resize_digit(image, digit_size=16)

    assert result.size == (8, 16)


@pytest.mark.parametrize("digit_size", [0, -1])
def test_resize_digit_rejects_invalid_size(
    digit_size: int,
) -> None:
    """Reject non-positive target dimensions."""
    image = Image.new("L", (20, 20), color=255)

    with pytest.raises(ValueError, match="digit_size"):
        resize_digit(image, digit_size=digit_size)


# Digit centering


def test_center_digit_output_size() -> None:
    """Verify the dimensions of the centered image."""
    image = Image.new("L", (10, 20), color=255)

    result = center_digit(image)

    assert result.size == (IMAGE_SIZE, IMAGE_SIZE)
    assert result.mode == "L"


def test_center_digit_symmetric_foreground() -> None:
    """Center a symmetric digit within the canvas."""
    image = Image.new("L", (10, 20), color=255)

    result = center_digit(image)

    assert result.getbbox() == (9, 4, 19, 24)


def test_center_digit_center_of_mass() -> None:
    """Verify intensity-weighted center-of-mass alignment."""
    image = Image.new("L", (20, 20), color=0)

    draw = ImageDraw.Draw(image)
    draw.rectangle(
        (0, 0, 9, 19),
        fill=255,
    )

    result = center_digit(image)

    pixels = np.asarray(result, dtype=np.float64)

    y_coords, x_coords = np.indices(pixels.shape)

    total_mass = pixels.sum()

    center_x = (x_coords * pixels).sum() / total_mass
    center_y = (y_coords * pixels).sum() / total_mass

    target_center = (IMAGE_SIZE - 1) / 2

    assert center_x == pytest.approx(target_center, abs=1.0)
    assert center_y == pytest.approx(target_center, abs=1.0)


def test_center_digit_preserves_pixel_mass() -> None:
    """Ensure centering does not discard foreground pixels."""
    image = Image.new("L", (10, 20), color=255)

    result = center_digit(image)

    assert np.asarray(result).sum() == np.asarray(image).sum()


def test_center_digit_rejects_oversized_image() -> None:
    """Reject digits larger than the target canvas."""
    image = Image.new("L", (40, 40), color=255)

    with pytest.raises(ValueError, match="canvas"):
        center_digit(image)


def test_center_digit_rejects_empty_image() -> None:
    """Reject images with zero foreground mass."""
    image = Image.new("L", (20, 20), color=0)

    with pytest.raises(ValueError, match="empty digit"):
        center_digit(image)


@pytest.mark.parametrize("image_size", [0, -1])
def test_center_digit_rejects_invalid_canvas_size(
    image_size: int,
) -> None:
    """Reject non-positive canvas dimensions."""
    image = Image.new("L", (10, 10), color=255)

    with pytest.raises(ValueError, match="image_size"):
        center_digit(image, image_size=image_size)


# Complete image preparation


def test_prepare_image_output(
    sample_image: Image.Image,
) -> None:
    """Verify the prepared image matches MNIST dimensions."""
    result = prepare_image(sample_image)

    assert result.mode == "L"
    assert result.size == (IMAGE_SIZE, IMAGE_SIZE)
    assert result.getpixel((0, 0)) == 0

    pixels = np.asarray(result)

    assert pixels.max() > 0
    assert pixels.min() == 0


def test_prepare_image_foreground_dimensions(
    sample_image: Image.Image,
) -> None:
    """Ensure the digit fits within its target dimensions."""
    result = prepare_image(sample_image)

    bounding_box = result.getbbox()

    assert bounding_box is not None

    left, top, right, bottom = bounding_box

    width = right - left
    height = bottom - top

    assert width <= DIGIT_SIZE
    assert height <= DIGIT_SIZE


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
def test_prepare_image_supports_color_modes(
    sample_image: Image.Image,
    mode: str,
) -> None:
    """Support different input image color modes."""
    image = sample_image.convert(mode)

    result = prepare_image(image)

    assert result.mode == "L"
    assert result.size == (IMAGE_SIZE, IMAGE_SIZE)


def test_prepare_image_supports_both_foregrounds(
    sample_image: Image.Image,
) -> None:
    """Produce equivalent results for both foreground orientations."""
    inverted_image = ImageOps.invert(sample_image)

    first = prepare_image(sample_image)
    second = prepare_image(inverted_image)

    assert np.array_equal(
        np.asarray(first),
        np.asarray(second),
    )


@pytest.mark.parametrize("color", [0, 255])
def test_prepare_image_rejects_blank_images(
    color: int,
) -> None:
    """Reject blank black and white images."""
    image = Image.new("L", (100, 100), color=color)

    with pytest.raises(ValueError, match="No digit detected"):
        prepare_image(image)


def test_prepare_image_custom_dimensions(
    sample_image: Image.Image,
) -> None:
    """Support custom canvas and digit dimensions."""
    result = prepare_image(
        sample_image,
        image_size=32,
        digit_size=24,
    )

    assert result.size == (32, 32)


@pytest.mark.parametrize("digit_size", [0, -1, 29])
def test_prepare_image_rejects_invalid_digit_size(
    sample_image: Image.Image,
    digit_size: int,
) -> None:
    """Reject digits that cannot fit within the canvas."""
    with pytest.raises(ValueError, match="digit_size"):
        prepare_image(
            sample_image,
            image_size=28,
            digit_size=digit_size,
        )


def test_prepare_image_does_not_modify_input(
    sample_image: Image.Image,
) -> None:
    """Ensure preprocessing does not mutate the original image."""
    original_pixels = np.asarray(sample_image).copy()

    prepare_image(sample_image)

    assert np.array_equal(
        np.asarray(sample_image),
        original_pixels,
    )


# Tensor conversion and normalization


def test_create_transform_output_shape(
    normalization_stats: NormalizationStats,
) -> None:
    """Verify that transformations produce channel-first tensors."""
    image = Image.new("L", (28, 28), color=128)

    transform = create_transform(
        mean=normalization_stats.mean,
        std=normalization_stats.std,
    )

    result = transform(image)

    assert isinstance(result, torch.Tensor)
    assert result.shape == INPUT_SHAPE
    assert result.dtype == torch.float32


@pytest.mark.parametrize("pixel_value", [0, 128, 255])
def test_create_transform_normalization(
    pixel_value: int,
    normalization_stats: NormalizationStats,
) -> None:
    """Verify scaling and normalization mathematically."""
    image = Image.new(
        "L",
        (28, 28),
        color=pixel_value,
    )

    transform = create_transform(
        mean=normalization_stats.mean,
        std=normalization_stats.std,
    )

    result = transform(image)

    expected_value = (
        pixel_value / 255.0 - normalization_stats.mean
    ) / normalization_stats.std

    expected_tensor = torch.full(
        INPUT_SHAPE,
        expected_value,
        dtype=torch.float32,
    )

    torch.testing.assert_close(
        result,
        expected_tensor,
    )


@pytest.mark.parametrize(
    "mean",
    [float("nan"), float("inf"), float("-inf")],
)
def test_create_transform_rejects_invalid_mean(
    mean: float,
) -> None:
    """Reject non-finite normalization means."""
    with pytest.raises(ValueError, match="mean"):
        create_transform(mean=mean, std=0.3081)


@pytest.mark.parametrize(
    "std",
    [0.0, -0.1, float("nan"), float("inf"), float("-inf")],
)
def test_create_transform_rejects_invalid_std(
    std: float,
) -> None:
    """Reject non-positive or non-finite standard deviations."""
    with pytest.raises(ValueError, match="std"):
        create_transform(mean=0.1307, std=std)


# Complete preprocessing pipeline


def test_preprocess_image_output(
    sample_image: Image.Image,
    normalization_stats: NormalizationStats,
) -> None:
    """Verify the final model-ready input tensor."""
    result = preprocess_image(
        sample_image,
        mean=normalization_stats.mean,
        std=normalization_stats.std,
    )

    assert isinstance(result, torch.Tensor)
    assert result.shape == (1, *INPUT_SHAPE)
    assert result.dtype == torch.float32
    assert result.device.type == "cpu"
    assert torch.isfinite(result).all().item()


def test_preprocess_image_normalized_range(
    sample_image: Image.Image,
    normalization_stats: NormalizationStats,
) -> None:
    """Ensure normalized pixels remain within the expected range."""
    mean = normalization_stats.mean
    std = normalization_stats.std

    result = preprocess_image(
        sample_image,
        mean=mean,
        std=std,
    )

    expected_min = (0.0 - mean) / std
    expected_max = (1.0 - mean) / std

    tolerance = 1e-6

    assert result.min().item() >= expected_min - tolerance
    assert result.max().item() <= expected_max + tolerance


def test_preprocess_image_is_deterministic(
    sample_image: Image.Image,
    normalization_stats: NormalizationStats,
) -> None:
    """Ensure identical inputs produce identical tensors."""
    first = preprocess_image(
        sample_image,
        mean=normalization_stats.mean,
        std=normalization_stats.std,
    )

    second = preprocess_image(
        sample_image,
        mean=normalization_stats.mean,
        std=normalization_stats.std,
    )

    torch.testing.assert_close(
        first,
        second,
        rtol=0.0,
        atol=0.0,
    )


def test_preprocess_image_rejects_blank_image(
    blank_image: Image.Image,
    normalization_stats: NormalizationStats,
) -> None:
    """Propagate blank-image errors from image preparation."""
    with pytest.raises(ValueError, match="No digit detected"):
        preprocess_image(
            blank_image,
            mean=normalization_stats.mean,
            std=normalization_stats.std,
        )
