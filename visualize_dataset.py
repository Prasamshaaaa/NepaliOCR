import matplotlib.pyplot as plt
from torchvision import datasets, transforms

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor()
])

dataset = datasets.ImageFolder(
    "datasets/handwritten/raw/data/train",
    transform=transform
)

fig, axes = plt.subplots(2, 5, figsize=(12, 5))

for i, ax in enumerate(axes.flat):
    image, label = dataset[i]
    ax.imshow(image.squeeze(0), cmap="gray")
    ax.set_title(dataset.classes[label], fontsize=16)
    ax.axis("off")

plt.tight_layout()
plt.show()