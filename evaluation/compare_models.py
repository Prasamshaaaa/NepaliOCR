
import torch
from collections import Counter

from src.ocr.cnn_model import NepaliCNN
from training.data_loader import test_loader, test_dataset


# Load baseline model
baseline_model = NepaliCNN()
baseline_model.load_state_dict(
    torch.load("models/nepali_cnn.pth", map_location="cpu")
)
baseline_model.eval()


# Load augmented model
augmented_model = NepaliCNN()
augmented_model.load_state_dict(
    torch.load("models/nepali_cnn_augmented.pth", map_location="cpu")
)
augmented_model.eval()

print("Both models loaded successfully!")


# Characters we want to investigate
target_characters = ["औ", "ब", "छ"]

target_indices = {
    test_dataset.class_to_idx[char]: char
    for char in target_characters
}


# Store comparison results
results = {
    char: {
        "baseline_correct": 0,
        "augmented_correct": 0,
        "both_correct": 0,
        "both_wrong": 0,
        "baseline_only_correct": 0,
        "augmented_only_correct": 0
    }
    for char in target_characters
}


# Store the characters predicted incorrectly by the augmented model
error_destinations = {
    char: Counter()
    for char in target_characters
}


# Compare both models on identical test images
with torch.no_grad():

    for images, labels in test_loader:

        baseline_predictions = baseline_model(images).argmax(dim=1)
        augmented_predictions = augmented_model(images).argmax(dim=1)

        for i in range(len(labels)):

            actual = labels[i].item()

            if actual not in target_indices:
                continue

            character = target_indices[actual]

            baseline_prediction = baseline_predictions[i].item()
            augmented_prediction = augmented_predictions[i].item()

            baseline_correct = baseline_prediction == actual
            augmented_correct = augmented_prediction == actual

            if baseline_correct:
                results[character]["baseline_correct"] += 1

            if augmented_correct:
                results[character]["augmented_correct"] += 1

            if baseline_correct and augmented_correct:
                results[character]["both_correct"] += 1

            elif not baseline_correct and not augmented_correct:
                results[character]["both_wrong"] += 1

            elif baseline_correct:
                results[character]["baseline_only_correct"] += 1

            else:
                results[character]["augmented_only_correct"] += 1

            # Record augmented model errors when baseline is correct
            if baseline_correct and not augmented_correct:

                predicted_character = test_dataset.classes[
                    augmented_prediction
                ]

                error_destinations[character][predicted_character] += 1


# Display comparison results
print("\nMODEL COMPARISON RESULTS")

for character, counts in results.items():

    print(f"\nCharacter: {character}")

    for metric, value in counts.items():
        print(f"{metric}: {value}")


# Display augmented model error destinations
print("\nAUGMENTED MODEL ERROR DESTINATIONS")

for character, errors in error_destinations.items():

    print(f"\nActual character: {character}")

    if not errors:
        print("No additional errors.")

    for predicted, count in errors.most_common():
        print(f"Predicted as {predicted}: {count}")
