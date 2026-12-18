import torch
import matplotlib.pyplot as plt

from src.ocr.cnn_model import NepaliCNN
from training.data_loader import test_loader, test_dataset

# Recreates the CNN architecture
model = NepaliCNN()

# Loads the trained weights
model.load_state_dict(
    torch.load("models/nepali_cnn.pth", map_location="cpu")
)

model.eval()

print("Model loaded successfully!")


# Stores incorrectly classified images
misclassified = []

with torch.no_grad():

    correct_samples = []

    for images, labels in test_loader:

        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        for i in range(len(labels)):

            if predictions[i] != labels[i]:

                misclassified.append((
                    images[i],
                    labels[i].item(),
                    predictions[i].item()
                ))
            else:
                correct_samples.append((
                    images[i],
                    labels[i].item()
                ))

print("Total misclassified images:", len(misclassified))

# Gets the class indices for the two characters
actual_index = test_dataset.class_to_idx["औ"]
predicted_index = test_dataset.class_to_idx["ओ"]

# Filters only औ -> ओ mistakes
target_errors = [
    item for item in misclassified
    if item[1] == actual_index and item[2] == predicted_index
]

print("औ predicted as ओ:", len(target_errors))

fig, axes = plt.subplots(2, 6, figsize=(12, 5))

for i, ax in enumerate(axes.flat):

    if i < len(target_errors):
        image, actual, predicted = target_errors[i]

        ax.imshow(image.squeeze(), cmap="gray")
        ax.set_title(
            f"Actual: औ\nPredicted: ओ"
        )

    ax.axis("off")

plt.tight_layout()
plt.show()

# Select correctly recognized औ and ओ examples
comparison = [
    (image, label)
    for image, label in correct_samples
    if label in [actual_index, predicted_index]
]

# Select up to 5 correctly recognized examples of each character
selected = []

for character_index in [actual_index, predicted_index]:

    samples = [
        (image, label)
        for image, label in comparison
        if label == character_index
    ]

    selected.extend(samples[:5])

print("\nCorrectly classified examples:")
print("औ:", sum(1 for _, label in comparison if label == actual_index))
print("ओ:", sum(1 for _, label in comparison if label == predicted_index))
print("Selected images:", len(selected))

fig, axes = plt.subplots(2, 5, figsize=(12, 5))

for i, ax in enumerate(axes.flat):
    if i < len(selected):
        image, label = selected[i]
        character = "Au" if label == actual_index else "O"

        ax.imshow(image.squeeze(), cmap="gray")
        ax.set_title(f"Correct: {character}")

    ax.axis("off")

plt.tight_layout()
plt.show()