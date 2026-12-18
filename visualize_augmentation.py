import matplotlib.pyplot as plt

from torchvision import datasets, transforms

train_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.RandomRotation(degrees=10),
    transforms.RandomAffine(
        degrees=0,
        translate=(0.05, 0.05)
    ),
    transforms.ToTensor()
])

dataset = datasets.ImageFolder(
    "datasets/handwritten/raw/data/train",
    transform=train_transform
)

fig, axes = plt.subplots(1, 5, figsize=(12, 4))

for i, ax in enumerate(axes):
    image, label = dataset[i]

    ax.imshow(image.squeeze(), cmap="gray")
    ax.set_title(dataset.classes[label], fontsize=14)
    ax.axis("off")

plt.tight_layout()
plt.show()