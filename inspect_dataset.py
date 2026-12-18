from torchvision import datasets, transforms

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor()
])

train_data = datasets.ImageFolder(
    "datasets/handwritten/raw/data/train",
    transform=transform
)

test_data = datasets.ImageFolder(
    "datasets/handwritten/raw/data/test",
    transform=transform
)

print("Training samples:", len(train_data))
print("Testing samples:", len(test_data))
print("Number of classes:", len(train_data.classes))
print("First 10 classes:", train_data.classes[:10])

image, label = train_data[0]

print("Image shape:", image.shape)
print("Label index:", label)
print("Character:", train_data.classes[label])