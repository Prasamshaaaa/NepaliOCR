from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Applies augmentation to training images
train_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),

# rotates an image randomly between -10° and +10°
    transforms.RandomRotation(degrees=10),

# shifts an image slightly horizontally and vertically
    transforms.RandomAffine(
        degrees=0,
        translate=(0.05, 0.05)
    ),
# converts the image into a PyTorch tensor with pixel values scaled to 0–1
    transforms.ToTensor()
])


# Keeps test images unchanged
test_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor()
])

# Loads handwritten Nepali training images and their labels
train_dataset = datasets.ImageFolder(
    "datasets/handwritten/raw/data/train",
    transform=train_transform
)

# Loads handwritten Nepali testing images and their labels
test_dataset = datasets.ImageFolder(
    "datasets/handwritten/raw/data/test",
    transform=test_transform
)

# Groups training images into batches of 32 and shuffles them
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

# Groups testing images into batches of 32 without shuffling
test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)

# Checks whether training and testing use identical class labels
assert train_dataset.classes == test_dataset.classes

print("Class mappings are consistent!")

# Retrieves one batch of training images and labels
images, labels = next(iter(train_loader))

print("Image batch shape:", images.shape)
print("Label batch shape:", labels.shape)
print("First 10 labels:", labels[:10])

