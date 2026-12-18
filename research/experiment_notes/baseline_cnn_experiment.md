# Experiment 01: Baseline CNN for Handwritten Nepali Character Recognition

## 1. Objective

To establish a baseline handwritten Nepali character classification model using a Convolutional Neural Network (CNN) implemented in PyTorch.

## 2. Dataset

- Dataset: Nepali Handwritten Characters Dataset
- Total images: 11,600
- Training images: 9,280
- Testing images: 2,320
- Number of classes: 58
- Image dimensions: 28 × 28 pixels
- Image type: Grayscale
- Task: Isolated handwritten character classification

## 3. Model Architecture

A custom CNN consisting of:

- Convolutional layer 1: 1 input channel, 16 output channels, 3 × 3 kernel.
- Max pooling: 2 × 2.
- Convolutional layer 2: 16 input channels, 32 output channels, 3 × 3 kernel.
- Max pooling: 2 × 2.
- Fully connected layer: 1568 → 128.
- Output layer: 128 → 58 classes.
- Activation: ReLU.

## 4. Training Configuration

- Framework: PyTorch
- Optimizer: Adam
- Learning rate: 0.001
- Loss function: CrossEntropyLoss
- Batch size: 32
- Epochs: 10
- Hardware: CPU

## 5. Experimental Results

| Metric | Result |
|---|---:|
| First training run test accuracy | 87.11% |
| Second training run test accuracy | 86.08% |
| Second run final training loss | 0.1168 |

The second training run was used to generate the saved model checkpoint and subsequent evaluation results.

## 6. Per-Character Evaluation

### Best-performing characters

- १: 100%
- ९: 100%
- Several other characters achieved 97.5%.

### Lowest-performing characters

- झ: 62.5%
- म: 65%
- अ: 67.5%
- इ: 67.5%
- औ: 70%
- क्ष: 70%

Each character class contains 40 test samples.

## 7. Major Confusion Patterns

| Actual character | Predicted character | Misclassified samples |
|---|---|---:|
| औ | ओ | 11 |
| म | भ | 8 |
| ४ | ५ | 6 |
| झ | ज्ञ | 5 |
| ज्ञ | ज | 5 |

## 8. Observations

1. The CNN achieved promising baseline performance on isolated handwritten Nepali character classification.
2. Performance varies considerably across character classes.
3. Certain characters, including झ, म, अ, इ and औ, require further investigation.
4. Some visually or structurally similar characters are frequently confused.
5. The 28 × 28 image resolution may limit the model's ability to capture fine character details.
6. The current evaluation does not establish writer-independent generalization.

## 9. Limitations

- The dataset contains isolated characters, not words, lines or full documents.
- Writer-independent separation between training and testing data is not documented.
- Only 40 test samples are available per character.
- No validation set was used for model selection.
- The current experiment evaluates classification accuracy, not OCR sequence recognition.

## 10. Saved Model

Checkpoint: `models/nepali_cnn.pth`

## 11. Future Investigation

- Inspect incorrectly classified image samples.
- Investigate the effect of higher-resolution inputs.
- Evaluate precision, recall and F1-score.
- Explore data augmentation.
- Compare alternative CNN architectures.
- Investigate writer-independent evaluation when suitable data becomes available.