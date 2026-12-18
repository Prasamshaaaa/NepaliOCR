import torch
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from src.ocr.cnn_model import NepaliCNN
from training.data_loader import test_loader, test_dataset

# Creates the CNN architecture
model = NepaliCNN()

# Loads the previously saved model weights
model.load_state_dict(
    torch.load("models/nepali_cnn_augmented.pth", map_location="cpu")
)

# Switches the model to evaluation mode
model.eval()

print("Trained model loaded successfully!")

# Stores the actual and predicted character labels
all_labels = []
all_predictions = []

# Disables gradient calculations during evaluation
with torch.no_grad():

    for images, labels in test_loader:

        # Generates predictions
        outputs = model(images)

        # Selects the class with the highest score
        _, predicted = torch.max(outputs, 1)

        # Stores actual and predicted labels
        all_labels.extend(labels.numpy())
        all_predictions.extend(predicted.numpy())

print("Total test images:", len(all_labels))
print("Total predictions:", len(all_predictions))

# Calculates the confusion matrix
cm = confusion_matrix(
    all_labels,
    all_predictions
)

# Calculates correct predictions for each character
correct_per_class = cm.diagonal()

# Calculates total test samples for each character
total_per_class = cm.sum(axis=1)

# Calculates accuracy for each character
class_accuracy = correct_per_class / total_per_class

print("\nPer-character accuracy:")

for i, character in enumerate(test_dataset.classes):
    print(
        f"{character}: "
        f"{class_accuracy[i] * 100:.2f}%"
    )
    
# Stores incorrect classification pairs
errors = []

for i in range(len(cm)):
    for j in range(len(cm)):
        if i != j and cm[i, j] > 0:
            errors.append((
                cm[i, j],
                test_dataset.classes[i],
                test_dataset.classes[j],
                i,
                j
            ))

# Sorts errors from most frequent to least frequent
errors.sort(reverse=True)

print("\nTop 10 confused character pairs:")

for count, actual, predicted, i, j in errors[:10]:
    print(
        f"Actual: {actual} ({i}) -> "
        f"Predicted: {predicted} ({j}) | "
        f"Count: {count}"
    )

# Creates a visualization of the confusion matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=list(range(len(test_dataset.classes)))
)

# Displays the confusion matrix
fig, ax = plt.subplots(figsize=(20, 20))

# Uses a Windows font that supports Devanagari
plt.rcParams["font.family"] = "Nirmala UI"

display.plot(
    ax=ax,
    xticks_rotation="vertical",
    cmap="Blues",
    colorbar=True,
    include_values=False
)

plt.xticks(fontsize=7)
plt.yticks(fontsize=7)

plt.title("Nepali Character Confusion Matrix (Class Indices)")
plt.tight_layout()
plt.show()