# DigitVision — Dataset Documentation

## 1. Overview

DigitVision uses the **MNIST (Modified National Institute of Standards and Technology) database** as its initial dataset.

MNIST is a handwritten digit dataset containing grayscale images of digits from 0 to 9.

Each image represents one handwritten digit and has an associated numerical label.

### Dataset characteristics

| Property | Value |
|---|---|
| Dataset | MNIST |
| Task | Image classification |
| Number of classes | 10 |
| Classes | 0–9 |
| Image dimensions | 28 × 28 pixels |
| Color channels | 1 (grayscale) |
| Training images | 60,000 |
| Test images | 10,000 |
| Total images | 70,000 |
| Image format | Grayscale |
| Original pixel range | 0–255 |
| Label type | Integer (0–9) |

---

## 2. Dataset Structure

The MNIST dataset is downloaded using `torchvision.datasets.MNIST`.

The expected directory structure is:

```text
data/
└── raw/
    └── MNIST/
        └── raw/
            ├── train-images-idx3-ubyte
            ├── train-images-idx3-ubyte.gz
            ├── train-labels-idx1-ubyte
            ├── train-labels-idx1-ubyte.gz
            ├── t10k-images-idx3-ubyte
            ├── t10k-images-idx3-ubyte.gz
            ├── t10k-labels-idx1-ubyte
            └── t10k-labels-idx1-ubyte.gz
```

The dataset root passed to torchvision should be:

```python
root = "data/raw"
```

The MNIST loader manages the `MNIST/raw/` subdirectory internally.

Do not pass `data/raw/MNIST/raw` as the dataset root.

---

## 3. Dataset Splits

MNIST provides two official datasets.

### 3.1 Training Dataset

- Contains 60,000 images.
- Used to train neural network models.
- Model parameters are updated using training samples.

### 3.2 Test Dataset

- Contains 10,000 images.
- Used for final model evaluation.
- Must not be used to update model parameters.

### Validation Dataset

MNIST does not provide a separate official validation split.

For model selection and hyperparameter tuning, we should create a validation split from the original training dataset.

Recommended initial approach:

- Training: 54,000 images.
- Validation: 6,000 images.
- Test: 10,000 images.

Use a reproducible random split with an appropriate seed.

The test dataset should remain untouched during model development and selection.

---

## 4. Image Representation

Every MNIST image has:

- Height: 28 pixels.
- Width: 28 pixels.
- Channels: 1.

The original image is represented as a two-dimensional grayscale image.

After conversion into a PyTorch tensor, the expected individual image shape is:

```python
[1, 28, 28]
```

The dimensions represent:

```text
[Channels, Height, Width]
```

When images are loaded in batches, the expected shape is:

```python
[Batch Size, Channels, Height, Width]
```

For example:

```python
[64, 1, 28, 28]
```

This represents:

- 64 images.
- 1 grayscale channel per image.
- 28 pixels in height.
- 28 pixels in width.

---

## 5. Pixel Values and Normalization

### 5.1 Original Pixel Values

MNIST images contain grayscale pixel values ranging from:

```text
0 to 255
```

Typically:

- 0 represents black.
- 255 represents white.

### 5.2 Tensor Conversion

Using:

```python
transforms.ToTensor()
```

converts a PIL image into a PyTorch tensor.

For standard 8-bit grayscale images, pixel values are converted to floating-point values in:

```text
0.0 to 1.0
```

The output shape becomes:

```python
[1, 28, 28]
```

The data type is:

```python
torch.float32
```

### 5.3 Normalization

Normalization transforms pixel values using:

\[
x_{normalized} = \frac{x-\mu}{\sigma}
\]

Where:

- \(x\) is the original tensor pixel value.
- \(\mu\) is the mean.
- \(\sigma\) is the standard deviation.

The commonly used MNIST training-set statistics are approximately:

```python
mean = 0.1307
std = 0.3081
```

Example:

```python
transforms.Normalize((0.1307,), (0.3081,))
```

This transforms the pixel distribution to a more suitable scale for model training.

The same normalization values must be used during inference.

Do not apply normalization twice.

---

## 6. Data Loading with PyTorch

MNIST should be loaded using:

```python
from torchvision import datasets, transforms

transform = transforms.Compose(
    [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
)

train_dataset = datasets.MNIST(
    root="data/raw", train=True, download=True, transform=transform
)

test_dataset = datasets.MNIST(
    root="data/raw", train=False, download=True, transform=transform
)
```

The datasets can then be passed to PyTorch DataLoaders.

Example:

```python
from torch.utils.data import DataLoader

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
```

### DataLoader conventions

- Use `shuffle=True` for the training DataLoader.
- Use `shuffle=False` for validation and test DataLoaders.
- Keep batch size configurable.
- Use a reproducible generator when reproducible shuffling or splitting is required.

---

## 7. Dataset Implementation Location

Dataset-related implementation belongs in:

```text
src/digitvision/ml/dataset.py
```

Responsibilities:

- Load MNIST datasets.
- Create training, validation and test splits.
- Configure DataLoaders.
- Keep dataset loading reusable.
- Avoid mixing dataset loading with model training.

Image transformations and preprocessing utilities belong in:

```text
src/digitvision/ml/preprocess.py
```

Avoid duplicating preprocessing logic across notebooks, training scripts and inference code.

---

## 8. Data Preprocessing for User Images

The application will eventually receive images created outside the MNIST dataset.

These images may have:

- Different dimensions.
- RGB or RGBA color channels.
- Different backgrounds.
- Different foreground/background polarity.
- Different brightness and contrast.
- Different amounts of whitespace.
- Different digit positions and sizes.

Therefore, application images cannot simply be resized and passed to the model without considering the training data distribution.

The inference preprocessing pipeline must eventually handle:

1. Image validation.
2. Color conversion or grayscale conversion.
3. Foreground and background handling.
4. Digit detection or foreground bounding box extraction where appropriate.
5. Aspect-ratio-preserving resizing.
6. Centering and padding to the expected dimensions.
7. Conversion to a tensor.
8. Normalization using the model's training configuration.

The exact preprocessing strategy must be established through experiments and tested against actual user-drawn and uploaded images.

Do not assume that every uploaded image has MNIST's black-background/white-digit convention.

Document any changes to preprocessing and ensure training and inference remain compatible.

---

## 9. Data Integrity and Reproducibility

Follow these rules:

- Never modify the original downloaded MNIST files.
- Keep raw and processed data separate.
- Use fixed random seeds for reproducible dataset splits.
- Do not use test data for training or hyperparameter tuning.
- Avoid data leakage between training and validation sets.
- Record relevant dataset and preprocessing configurations.
- Keep dataset loading independent of model architecture.

Large dataset files should not be committed to Git.

---

## 10. Dataset Testing

Tests should verify:

- Dataset loading succeeds.
- Training and test datasets have the expected sizes.
- Images have the correct tensor shape.
- Image tensors use the expected data type.
- Labels are integers from 0 to 9.
- Pixel values are finite.
- Preprocessing produces the expected output dimensions.
- Dataset splits do not overlap.

Tests belong under:

```text
tests/ml/
```

---

## 11. Current Dataset Status

The MNIST dataset has been downloaded into:

```text
data/raw/MNIST/raw/
```

The dataset exploration notebook is:

```text
notebooks/01_exploration.ipynb
```

The dataset loading and preprocessing modules will be implemented and refined as part of the ML development phases.

Update this document whenever the dataset, split strategy or preprocessing configuration changes.
