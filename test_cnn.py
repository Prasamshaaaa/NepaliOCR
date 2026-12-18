
import torch
from src.ocr.cnn_model import NepaliCNN


# Creates an instance of our CNN model
model = NepaliCNN()

# Creates 10 random grayscale images of size 28x28
sample_images = torch.randn(10, 1, 28, 28)

# Passes the images through the CNN
output = model(sample_images)

# Displays the input and output dimensions
print("Input shape:", sample_images.shape)
print("Output shape:", output.shape)
