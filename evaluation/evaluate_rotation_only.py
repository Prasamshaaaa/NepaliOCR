import torch

from src.ocr.cnn_model import NepaliCNN
from training.data_loader import test_loader, test_dataset


# Load rotation-only model
model = NepaliCNN()

model.load_state_dict(
    torch.load(
        "models/nepali_cnn_rotation_only.pth",
        map_location="cpu"
    )
)

model.eval()

print("Rotation-only model loaded successfully!")


# Track correct predictions for each character
correct = [0] * len(test_dataset.classes)
total = [0] * len(test_dataset.classes)


# Evaluate model
with torch.no_grad():

    for images, labels in test_loader:

        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        for i in range(len(labels)):

            actual = labels[i].item()

            total[actual] += 1

            if predictions[i].item() == actual:
                correct[actual] += 1


# Display per-character accuracy
print("\nROTATION-ONLY PER-CHARACTER ACCURACY")

for index, character in enumerate(test_dataset.classes):

    accuracy = 100 * correct[index] / total[index]

    print(f"{character}: {accuracy:.2f}%")