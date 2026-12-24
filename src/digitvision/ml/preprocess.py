"""Image preprocessing utilities for handwritten digit recognition."""

from collections.abc import Sequence

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision.transforms import v2

from digitvision.ml.config import (
    DIGIT_SIZE,
    FOREGROUND_THRESHOLD,
    IMAGE_SIZE,
)


def convert_to_grayscale(image: Image.Image) -> Image.Image:
    """Convert an image to grayscale, handling transparency.

    Transparent regions are composited onto a white background.

    Args:
        image: Input PIL image.

    Returns:
        Grayscale image in mode "L".
    """
    image = ImageOps.exif_transpose(image)

    if "A" in image.getbands() or "transparency" in image.info:
        rgba_image = image.convert("RGBA")

        background = Image.new(
            "RGBA",
            rgba_image.size,
            (255, 255, 255, 255),
        )

        image = Image.alpha_composite(background, rgba_image)

    return image.convert("L")


def ensure_white_foreground(image: Image.Image) -> Image.Image:
    """Ensure the image has a light digit on a dark background.

    Estimates the background intensity using pixels along the image
    borders and inverts the image when the background is light.

    Args:
        image: Grayscale input image.

    Returns:
        Image with MNIST-compatible foreground polarity.
    """
    pixels = np.asarray(image)

    border_pixels = np.concatenate(
        [
            pixels[0, :],
            pixels[-1, :],
            pixels[:, 0],
            pixels[:, -1],
        ]
    )

    if np.median(border_pixels) > 127:
        return ImageOps.invert(image)

    return image


def crop_digit(
    image: Image.Image,
    threshold: int = FOREGROUND_THRESHOLD,
) -> Image.Image:
    """Crop the image to the bounding box of the digit.

    Args:
        image: Grayscale image with a dark background.
        threshold: Minimum pixel intensity considered foreground.

    Returns:
        Cropped grayscale digit image.

    Raises:
        ValueError: If the image contains no detectable foreground.
    """
    if not 0 <= threshold < 255:
        raise ValueError("threshold must be in the range [0, 255).")

    mask = image.point(lambda pixel: 255 if pixel > threshold else 0)

    bounding_box = mask.getbbox()

    if bounding_box is None:
        raise ValueError("No digit detected in the input image.")

    return image.crop(bounding_box)


def resize_digit(
    image: Image.Image,
    digit_size: int = DIGIT_SIZE,
) -> Image.Image:
    """Resize a digit while preserving its aspect ratio.

    Args:
        image: Cropped grayscale digit image.
        digit_size: Maximum width and height of the resized digit.

    Returns:
        Resized grayscale image.
    """
    if digit_size < 1:
        raise ValueError("digit_size must be positive.")

    width, height = image.size

    scale = digit_size / max(width, height)

    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))

    return image.resize(
        (new_width, new_height),
        resample=Image.Resampling.LANCZOS,
    )


def center_digit(
    image: Image.Image,
    image_size: int = IMAGE_SIZE,
) -> Image.Image:
    """Place a digit on a square canvas and center its pixel mass.

    Args:
        image: Resized grayscale digit image.
        image_size: Width and height of the output canvas.

    Returns:
        Centered grayscale digit on a black background.
    """
    if image_size < 1:
        raise ValueError("image_size must be positive.")

    width, height = image.size

    if width > image_size or height > image_size:
        raise ValueError("Digit dimensions exceed the canvas size.")

    canvas = Image.new(
        "L",
        (image_size, image_size),
        color=0,
    )

    # Initially center the digit using its bounding box.
    offset_x = (image_size - width) // 2
    offset_y = (image_size - height) // 2

    canvas.paste(image, (offset_x, offset_y))

    # Calculate the intensity-weighted center of mass.
    pixels = np.asarray(canvas, dtype=np.float64)
    total_mass = pixels.sum()

    if total_mass == 0:
        raise ValueError("Cannot center an empty digit.")

    y_coords, x_coords = np.indices(pixels.shape)

    center_x = (x_coords * pixels).sum() / total_mass
    center_y = (y_coords * pixels).sum() / total_mass

    target_center = (image_size - 1) / 2

    shift_x = round(target_center - center_x)
    shift_y = round(target_center - center_y)

    # Restrict translation to avoid clipping the digit.
    shift_x = max(
        -offset_x,
        min(shift_x, image_size - width - offset_x),
    )

    shift_y = max(
        -offset_y,
        min(shift_y, image_size - height - offset_y),
    )

    centered_canvas = Image.new(
        "L",
        (image_size, image_size),
        color=0,
    )

    centered_canvas.paste(
        image,
        (offset_x + shift_x, offset_y + shift_y),
    )

    return centered_canvas


def prepare_image(
    image: Image.Image,
    image_size: int = IMAGE_SIZE,
    digit_size: int = DIGIT_SIZE,
    threshold: int = FOREGROUND_THRESHOLD,
) -> Image.Image:
    """Convert a user-provided image into an MNIST-like image.

    Args:
        image: Input PIL image containing a handwritten digit.
        image_size: Final square image size.
        digit_size: Maximum size of the digit within the canvas.
        threshold: Minimum foreground pixel intensity.

    Returns:
        Centered grayscale digit on a black background.
    """
    if not 0 < digit_size <= image_size:
        raise ValueError("digit_size must be positive and not exceed image_size.")

    image = convert_to_grayscale(image)
    image = ensure_white_foreground(image)
    image = crop_digit(image, threshold=threshold)
    image = resize_digit(image, digit_size=digit_size)
    image = center_digit(image, image_size=image_size)

    return image


def create_transform(
    mean: float,
    std: float,
    augmentations: Sequence[nn.Module] | None = None,
) -> v2.Compose:
    """Create an image transformation pipeline.

    Args:
        mean: Training-split pixel mean.
        std: Training-split pixel standard deviation.
        augmentations: Optional image transformations applied before
            normalization.

    Returns:
        Transformation pipeline for tensor conversion, optional
        augmentation and normalization.
    """
    if not np.isfinite(mean):
        raise ValueError("mean must be finite.")

    if not np.isfinite(std) or std <= 0:
        raise ValueError("std must be finite and positive.")

    transformations: list[nn.Module] = [
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
    ]

    if augmentations is not None:
        transformations.extend(augmentations)

    transformations.append(
        v2.Normalize(
            mean=(mean,),
            std=(std,),
        )
    )

    return v2.Compose(transformations)


def preprocess_image(
    image: Image.Image,
    mean: float,
    std: float,
    image_size: int = IMAGE_SIZE,
    digit_size: int = DIGIT_SIZE,
    threshold: int = FOREGROUND_THRESHOLD,
) -> torch.Tensor:
    """Prepare a handwritten digit image for model inference.

    Args:
        image: Input PIL image containing a handwritten digit.
        mean: Training-split pixel mean.
        std: Training-split pixel standard deviation.
        image_size: Final square image size.
        digit_size: Maximum size of the digit within the canvas.
        threshold: Minimum foreground pixel intensity.

    Returns:
        Normalized float32 tensor of shape
        (1, 1, image_size, image_size).
    """
    prepared_image = prepare_image(
        image,
        image_size=image_size,
        digit_size=digit_size,
        threshold=threshold,
    )

    transform = create_transform(mean=mean, std=std)

    tensor = transform(prepared_image)

    return tensor.unsqueeze(0)
