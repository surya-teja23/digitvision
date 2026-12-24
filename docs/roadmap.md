# DigitVision — Project Roadmap

## 1. Project Goal

Build a complete handwritten digit recognition application using the MNIST dataset, PyTorch, FastAPI and a frontend application.

The project has two objectives:

1. Develop a reliable digit classification model and understand the underlying ML/DL concepts.
2. Build an application that allows users to draw or upload handwritten digits and receive predictions.

Development will follow a structured learning and implementation process.

We will complete and understand the ML foundations before moving into application integration.

---

## 2. Project Development Principles

- Follow the phases in order.
- Understand concepts before implementing complex functionality.
- Keep learning notebooks organized.
- Move reusable functionality into Python modules when appropriate.
- Keep training, evaluation and inference separate.
- Test important functionality.
- Document experiments and architectural decisions.
- Do not skip foundational work just to reach application development.
- Do not mark tasks completed without verification.

---

## 3. Phase 1 — Machine Learning Fundamentals

**Goal:** Understand how machine learning works and the fundamentals required for image classification.

Topics:

- [ ] What is Machine Learning?
- [ ] Supervised and unsupervised learning.
- [ ] Classification and regression.
- [ ] Features and labels.
- [ ] Training, validation and test datasets.
- [ ] Data preprocessing.
- [ ] Overfitting and underfitting.
- [ ] Loss functions.
- [ ] Gradient descent.
- [ ] Model evaluation metrics.

Expected outcome:

Understand how a machine learning model learns from labeled data and how its performance is evaluated.

---

## 4. Phase 2 — Deep Learning Fundamentals

**Goal:** Understand neural networks and the mathematical foundations behind deep learning.

Topics:

- [ ] Artificial neural networks.
- [ ] Perceptrons.
- [ ] Weights and biases.
- [ ] Forward propagation.
- [ ] Activation functions.
- [ ] Multilayer perceptrons.
- [ ] Computational graphs.
- [ ] Backpropagation.
- [ ] Derivatives and gradients.
- [ ] Optimizers.
- [ ] Epochs, batches and iterations.
- [ ] Convolutional neural networks.
- [ ] Convolution operations.
- [ ] Filters and feature maps.
- [ ] Stride and padding.
- [ ] Pooling.
- [ ] Flattening.
- [ ] Fully connected layers.

Expected outcome:

Understand how neural networks and CNNs process images and learn useful features.

---

## 5. Phase 3 — PyTorch Fundamentals

**Goal:** Learn how to implement and train neural networks using PyTorch.

Topics:

- [ ] Introduction to PyTorch.
- [ ] Tensors.
- [ ] Tensor dimensions and shapes.
- [ ] Tensor operations.
- [ ] Broadcasting.
- [ ] Autograd.
- [ ] Dataset and DataLoader.
- [ ] Image transformations.
- [ ] Building models with `nn.Module`.
- [ ] Layers and activation functions.
- [ ] Loss functions.
- [ ] Optimizers.
- [ ] Forward pass.
- [ ] Backward pass.
- [ ] Training loops.
- [ ] `model.train()` and `model.eval()`.
- [ ] `torch.no_grad()` and `torch.inference_mode()`.
- [ ] GPU acceleration.
- [ ] Saving and loading models.
- [ ] Reproducibility.

Expected outcome:

Be able to build, train, evaluate and save a neural network using PyTorch.

---

## 6. Phase 4 — MNIST Dataset Exploration

**Goal:** Understand the actual dataset before building models.

Notebook:

`notebooks/01_exploration.ipynb`

Tasks:

- [x] Download the MNIST dataset.
- [x] Understand the dataset directory structure.
- [x] Load MNIST using torchvision.
- [x] Understand PIL images and PyTorch tensors.
- [x] Apply tensor transformations.
- [x] Inspect image dimensions and data types.
- [x] Inspect pixel ranges.
- [ ] Visualize representative samples from all classes.
- [ ] Analyze class distribution.
- [ ] Explore the dataset more thoroughly.

Expected outcome:

Understand MNIST images, labels, tensor representations and preprocessing.

---

## 7. Phase 5 — Baseline Neural Network

**Goal:** Build a simple neural network to establish a baseline before experimenting with CNNs.

Notebook:

`notebooks/02_baseline.ipynb`

Tasks:

- [ ] Prepare training, validation and test datasets.
- [ ] Create DataLoaders.
- [ ] Implement a fully connected neural network.
- [ ] Understand flattening for fully connected layers.
- [ ] Implement the forward pass.
- [ ] Select an appropriate classification loss function.
- [ ] Configure an optimizer.
- [ ] Implement the training loop.
- [ ] Track training and validation loss.
- [ ] Track accuracy.
- [ ] Evaluate the baseline model.
- [ ] Analyze incorrect predictions.

Expected outcome:

Train and evaluate a fully connected neural network on MNIST.

---

## 8. Phase 6 — CNN Experiments

**Goal:** Develop CNN models that can learn spatial features from handwritten digits.

Notebook:

`notebooks/03_cnn_experiments.ipynb`

Tasks:

- [ ] Implement a basic CNN.
- [ ] Understand convolutional layer dimensions.
- [ ] Experiment with different channel counts.
- [ ] Experiment with kernel sizes.
- [ ] Experiment with stride and padding.
- [ ] Experiment with pooling.
- [ ] Understand feature-map dimensions.
- [ ] Connect convolutional layers to fully connected layers.
- [ ] Train CNN models.
- [ ] Compare CNN performance with the baseline.
- [ ] Experiment with hyperparameters.
- [ ] Identify a suitable model architecture.

Expected outcome:

Develop a CNN that performs well on MNIST and understand the effects of architectural choices.

---

## 9. Phase 7 — Model Evaluation and Selection

**Goal:** Evaluate models properly and select a suitable model for the application.

Tasks:

- [ ] Evaluate the baseline model.
- [ ] Evaluate CNN experiments.
- [ ] Calculate accuracy.
- [ ] Calculate precision.
- [ ] Calculate recall.
- [ ] Calculate F1-score.
- [ ] Generate confusion matrices.
- [ ] Analyze incorrectly classified digits.
- [ ] Compare model performance.
- [ ] Select the final model.
- [ ] Document the model's strengths and limitations.

Expected outcome:

Select a model based on evaluation results rather than training accuracy alone.

---

## 10. Phase 8 — Model Persistence and Inference

**Goal:** Make the selected model usable outside the training notebook.

Tasks:

- [ ] Implement reusable model definitions in `src/digitvision/ml/model.py`.
- [ ] Implement model saving.
- [ ] Implement checkpoint saving where needed.
- [ ] Implement model loading.
- [ ] Implement reusable preprocessing.
- [ ] Implement inference in `src/digitvision/ml/inference.py`.
- [ ] Return predicted class.
- [ ] Return confidence or class probabilities.
- [ ] Test inference using MNIST test images.
- [ ] Verify CPU inference.
- [ ] Verify CUDA inference when available.

Expected outcome:

Load a trained model and generate predictions using a reusable Python interface.

---

## 11. Phase 9 — FastAPI Backend

**Goal:** Expose the trained model through an HTTP API.

Location:

`src/digitvision/backend/`

Tasks:

- [ ] Create the FastAPI application.
- [ ] Configure application lifecycle.
- [ ] Create health-check endpoint.
- [ ] Define prediction request and response schemas.
- [ ] Implement image upload endpoint.
- [ ] Validate uploaded images.
- [ ] Implement prediction service.
- [ ] Connect the prediction service to ML inference.
- [ ] Return predicted digit and confidence.
- [ ] Handle invalid images and inference errors.
- [ ] Add API tests.
- [ ] Document endpoints in `docs/api.md`.

Expected outcome:

A working API that accepts handwritten digit images and returns predictions.

---

## 12. Phase 10 — Frontend Development

**Goal:** Build the user interface for DigitVision.

The frontend framework is not yet selected.

Tasks:

- [ ] Choose frontend technology.
- [ ] Set up the frontend project.
- [ ] Create the application layout.
- [ ] Implement a drawing canvas.
- [ ] Implement a clear/reset function.
- [ ] Implement image upload.
- [ ] Connect to the FastAPI backend.
- [ ] Display loading states.
- [ ] Display predicted digits.
- [ ] Display confidence.
- [ ] Handle API errors.
- [ ] Test the complete user interaction.

Expected outcome:

A usable frontend that allows users to interact with the digit recognition model.

---

## 13. Phase 11 — Integration and Testing

**Goal:** Ensure all components work together.

Tasks:

- [ ] Connect the frontend to FastAPI.
- [ ] Connect FastAPI to the ML inference module.
- [ ] Test drawing-based predictions.
- [ ] Test uploaded-image predictions.
- [ ] Test invalid file handling.
- [ ] Test edge cases.
- [ ] Verify preprocessing consistency.
- [ ] Verify model loading and application startup.
- [ ] Test the complete prediction workflow.
- [ ] Fix integration issues.

Expected outcome:

A complete working DigitVision application.

---

## 14. Phase 12 — Docker and Deployment

**Goal:** Containerize and deploy the application.

Tasks:

- [ ] Create backend Dockerfile.
- [ ] Create frontend Dockerfile.
- [ ] Configure Docker Compose.
- [ ] Configure service communication.
- [ ] Configure model file access.
- [ ] Configure environment variables.
- [ ] Test the application using Docker Compose.
- [ ] Verify production configuration.
- [ ] Select deployment platform.
- [ ] Deploy the application.
- [ ] Document deployment instructions.

Expected outcome:

A containerized DigitVision application that can be deployed and accessed by users.

---

## 15. Current Project Status

The following reflects the known project state as of December 14, 2026.

### Project Setup

- [x] Initialize the Python project using uv.
- [x] Establish the project directory structure.
- [x] Create the documentation directory.
- [x] Download the MNIST dataset.
- [ ] Finalize PyTorch and torchvision CUDA 12.8 installation.
- [ ] Verify GPU availability.
- [ ] Finalize project dependency configuration.

### Documentation

- [x] Create `AGENTS.md`.
- [x] Create `docs/architecture.md`.
- [x] Create `docs/dataset.md`.
- [x] Create `docs/roadmap.md`.
- [ ] Create `docs/experiments.md`.
- [ ] Create `docs/model_card.md`.
- [ ] Create `docs/api.md`.
- [ ] Create PyTorch decision document.
- [ ] Create FastAPI decision document.

### Learning Progress

The learning sessions have covered:

- Machine learning and deep learning fundamentals.
- Neural network concepts.
- Forward propagation and backpropagation.
- CNN fundamentals.
- Convolutional layers and feature maps.
- Pooling.
- Flattening.
- PyTorch training and evaluation concepts.

The detailed lesson completion state should be maintained alongside this roadmap as the project progresses.

---

## 16. Rules for Updating This Roadmap

AI coding agents must follow these rules:

1. Do not mark a task complete simply because code was generated.
2. Mark tasks complete only after implementation and appropriate verification.
3. Update the roadmap when a milestone is completed.
4. Do not remove unfinished tasks without discussing the change.
5. Do not start later phases without considering their prerequisites.
6. Keep the current project status accurate.
7. Record significant changes to the development plan.
8. Distinguish learning completion from software implementation completion.

Use these status conventions:

- `[ ]` Not started.
- `[x]` Completed and verified.

For larger milestones, use explicit descriptions such as In Progress or Blocked when needed.

---

## 17. Final Goal

The final result should be a well-structured handwritten digit recognition application that:

- Uses a trained PyTorch CNN.
- Recognizes handwritten digits from 0 to 9.
- Accepts images through a frontend.
- Provides predictions through a FastAPI backend.
- Returns the predicted digit and confidence.
- Has automated tests.
- Is containerized using Docker.
- Has clear technical documentation.

The project should demonstrate both practical software engineering and a solid understanding of machine learning and deep learning.
