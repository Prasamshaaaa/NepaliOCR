
import torch
import torch.nn as nn
import torch.optim as optim

from src.ocr.cnn_model import NepaliCNN
from training.data_loader import train_loader, test_loader


# Creates our Nepali character recognition model
model = NepaliCNN()

# Measures the difference between predictions and actual labels
criterion = nn.CrossEntropyLoss()

# Updates model weights to minimize the classification loss
optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

# Defines how many times the model will process the entire training dataset
num_epochs = 10


# Repeats training for the specified number of epochs
for epoch in range(num_epochs):

    # Enables training behavior for the model
    model.train()

    running_loss = 0.0

    for images, labels in train_loader:

        # Generates predictions for the current batch
        outputs = model(images)

        # Measures prediction error against the correct labels
        loss = criterion(outputs, labels)

        # Clears gradients from the previous batch
        optimizer.zero_grad()

        # Calculates gradients using backpropagation
        loss.backward()

        # Updates model weights using the calculated gradients
        optimizer.step()

        # Adds the current batch loss to the running total
        running_loss += loss.item()

    # Calculates and displays the average loss for this epoch
    epoch_loss = running_loss / len(train_loader)

    print(
        f"Epoch [{epoch + 1}/{num_epochs}], "
        f"Loss: {epoch_loss:.4f}"
    )


# Switches the model into evaluation mode
model.eval()

# Initializes counters for evaluating model predictions
correct = 0
total = 0

# Disables gradient calculations during evaluation
with torch.no_grad():

    for images, labels in test_loader:

        # Generates predictions for the test images
        outputs = model(images)

        # Selects the class with the highest score
        _, predicted = torch.max(outputs, 1)

        # Counts correctly predicted characters
        total += labels.size(0)
        correct += (predicted == labels).sum().item()


# Calculates overall classification accuracy
accuracy = 100 * correct / total

print(f"Test Accuracy: {accuracy:.2f}%")

# Saves the trained model parameters
torch.save(
    model.state_dict(),
    "models/nepali_cnn_translation_only.pth"
)

print("Model saved successfully!")
