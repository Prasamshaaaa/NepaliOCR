
import torch
from src.ocr.crnn_model import NepaliCRNN

# Number of output classes (temporary test value)
num_classes = 72

# Create the model
model = NepaliCRNN(num_classes=num_classes)

# Create one dummy grayscale image: batch, channel, height, width
dummy_image = torch.randn(1, 1, 160, 700)

# Pass the image through the model
output = model(dummy_image)

print("Input shape:", dummy_image.shape)
print("Output shape:", output.shape)
print("Expected output shape: (175, 1, 72)")
