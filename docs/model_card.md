# DigitVision — Model Card

## 1. Model Overview

### Model Name

DigitVision Handwritten Digit Classifier

### Description

The DigitVision model is a deep learning image classification model designed to recognize handwritten digits from 0 to 9.

It is trained using the MNIST dataset and implemented with PyTorch.

The selected model is expected to use a Convolutional Neural Network (CNN) to learn spatial features from handwritten digit images.

### Model Information

| Property | Value |
|---|---|
| Project | DigitVision |
| Model name | Handwritten Digit Classifier |
| Model type | CNN |
| Framework | PyTorch |
| Dataset | MNIST |
| Task | Multiclass image classification |
| Number of classes | 10 |
| Input dimensions | 28 × 28 |
| Input channels | 1 |
| Output classes | 0–9 |
| Model status | Not yet trained/selected |

The final architecture and model configuration will be updated after experimentation.

---

## 2. Intended Use

### Primary Use

The model is intended to:

- Recognize handwritten digits from 0 to 9.
- Classify individual digit images.
- Support the DigitVision web application.
- Demonstrate practical deep learning and image classification concepts.

### Expected Input

The model expects an image representing a single handwritten digit.

The image must be converted into the input format expected by the trained model.

Expected tensor shape for a single image:

```python
[1, 1, 28, 28]
```

Where:

- 1: Batch size.
- 1: Grayscale channel.
- 28: Image height.
- 28: Image width.

For a batch of 64 images:

```python
[64, 1, 28, 28]
```

### Expected Output

The model produces ten class scores corresponding to digits 0–9.

These scores can be converted into probabilities using Softmax.

The predicted digit is the class with the highest score.

The application will return:

- Predicted digit.
- Confidence score.

---

## 3. Model Architecture

The final model architecture will be documented after CNN experiments.

The expected general architecture is:

```text
Input Image
    |
    v
Convolutional Layer
    |
    v
Activation Function
    |
    v
Pooling
    |
    v
Convolutional Layer
    |
    v
Activation Function
    |
    v
Pooling
    |
    v
Flatten
    |
    v
Fully Connected Layers
    |
    v
10 Class Scores
```

### Architecture Details

| Component | Configuration |
|---|---|
| Input | 1 × 28 × 28 |
| Convolutional layers | TBD |
| Activation functions | TBD |
| Pooling layers | TBD |
| Fully connected layers | TBD |
| Output features | 10 |
| Total parameters | TBD |

The exact architecture must match the implementation in:

```text
src/digitvision/ml/model.py
```

Do not treat this proposed architecture as the final trained model.

---

## 4. Training Data

### Dataset

MNIST (Modified National Institute of Standards and Technology).

### Dataset Characteristics

| Property | Value |
|---|---|
| Total images | 70,000 |
| Training images | 60,000 |
| Test images | 10,000 |
| Image dimensions | 28 × 28 |
| Channels | 1 |
| Classes | 10 |

### Dataset Splitting

The planned training configuration is:

| Split | Images |
|---|---:|
| Training | 54,000 |
| Validation | 6,000 |
| Test | 10,000 |

The validation dataset is created from the original MNIST training dataset.

The official test dataset is reserved for final evaluation.

Actual split configuration should be recorded after implementation.

### Preprocessing

The expected preprocessing pipeline includes:

1. Convert the image to grayscale.
2. Convert the image into a tensor.
3. Normalize pixel values.
4. Ensure the required input dimensions.

The actual preprocessing configuration must be recorded after the final model is selected.

---

## 5. Training Configuration

The final training configuration will be documented here.

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Optimizer | TBD |
| Loss function | CrossEntropyLoss (planned) |
| Learning rate | TBD |
| Batch size | TBD |
| Number of epochs | TBD |
| Random seed | TBD |
| Training device | TBD |
| CUDA version | 12.8 (cu128, intended) |

These are configuration placeholders, not verified training results.

---

## 6. Evaluation Results

The selected model must be evaluated on data not used for parameter updates.

### Performance Metrics

| Metric | Result |
|---|---|
| Training accuracy | TBD |
| Validation accuracy | TBD |
| Test accuracy | TBD |
| Precision | TBD |
| Recall | TBD |
| F1-score | TBD |
| Training duration | TBD |
| Number of parameters | TBD |

Multiclass precision, recall and F1-score must specify the averaging strategy used.

### Confusion Matrix

A confusion matrix will be generated to understand how frequently each digit is classified correctly or incorrectly.

It will help identify commonly confused digit pairs.

The actual confusion matrix will be produced after final evaluation.

### Evaluation Artifacts

Store relevant evaluation outputs in an organized location, such as:

```text
models/
└── evaluation/
    ├── confusion_matrix.png
    └── evaluation_results.json
```

Create this directory when evaluation artifacts are implemented.

---

## 7. Limitations

The model is initially trained on MNIST, which has a relatively consistent image format.

Real-world handwritten digit images may differ significantly.

Potential limitations include:

- Unusual handwriting styles.
- Poor image quality.
- Blurry images.
- Incorrect image orientation.
- Multiple digits in one image.
- Digits that are too small or too large.
- Different foreground/background conventions.
- Images with substantial noise.
- Images that do not contain a digit.

The model is designed for single-digit classification, not general handwriting recognition.

It should not be assumed to perform equally well on arbitrary real-world images without additional testing.

---

## 8. Confidence Interpretation

The model may return a probability distribution across ten classes.

For example:

```text
Digit 0: 0.01
Digit 1: 0.02
Digit 2: 0.03
Digit 3: 0.01
Digit 4: 0.90
Digit 5: 0.01
Digit 6: 0.00
Digit 7: 0.01
Digit 8: 0.00
Digit 9: 0.01
```

The predicted digit in this example is 4.

Its highest Softmax probability is 0.90.

Important:

Softmax confidence is not necessarily a calibrated probability of correctness.

A model can be highly confident and still make incorrect predictions.

The application should communicate confidence carefully and should not present it as a guarantee.

---

## 9. Ethical and Responsible Use

DigitVision is an educational image classification project.

The model should not be used as the sole basis for important decisions.

Potential risks include:

- Incorrect predictions.
- Poor performance on handwriting styles underrepresented in MNIST.
- Misinterpretation of confidence scores.
- Treating predictions as guaranteed results.

The application should clearly communicate that predictions are generated by a machine learning model and may be incorrect.

---

## 10. Model Artifacts and Persistence

The selected model will be stored under:

```text
models/
└── saved/
```

The preferred persistence approach is PyTorch state dictionaries.

Example artifact:

```text
models/saved/best_model.pth
```

The model architecture must be available in:

```text
src/digitvision/ml/model.py
```

Inference functionality must be available through:

```text
src/digitvision/ml/inference.py
```

The model artifact should be accompanied by sufficient configuration information to reproduce its architecture and preprocessing.

---

## 11. Deployment

The trained model will eventually be integrated into the FastAPI backend.

Expected inference flow:

```text
Frontend
   |
   v
FastAPI
   |
   v
Prediction Service
   |
   v
ML Inference Module
   |
   v
Trained CNN
   |
   v
Prediction Response
```

The model should be loaded once during application startup or through an appropriate lifecycle mechanism.

Training must remain separate from the production prediction API.

---

## 12. Version History

| Version | Status | Description |
|---|---|---|
| 0.1 | Planned | Initial MNIST classifier |
| 1.0 | Planned | First evaluated and selected CNN |

Update this table when actual model versions are produced.

---

## 13. Model Maintenance

Whenever the model is retrained or replaced:

1. Record the model version.
2. Record the architecture.
3. Record the dataset and preprocessing configuration.
4. Record the training configuration.
5. Record evaluation results.
6. Preserve the previous model artifact when appropriate.
7. Update this model card.
8. Verify inference compatibility.

Never overwrite documented performance results with unverified values.

---

## 14. Current Status

The final model has not yet been selected.

The following are pending:

- Baseline MLP training.
- CNN implementation.
- CNN experiments.
- Model comparison.
- Final model selection.
- Evaluation.
- Model persistence.
- Inference testing.

This document will be updated as the model development process progresses.
