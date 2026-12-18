
import torch
import torch.nn as nn
import torch.nn.functional as F


# Defines the CNN architecture for Nepali character recognition
class NepaliCNN(nn.Module):

    # Initializes all layers of our CNN
    def __init__(self):
        super(NepaliCNN, self).__init__()

        # Extracts 16 feature maps from the grayscale input image
        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=16,
            kernel_size=3,
            stride=1,
            padding=1
        )

        # Reduces the height and width of feature maps by half
        self.pool = nn.MaxPool2d(
            kernel_size=2,
            stride=2
        )

        # Extracts 32 additional features from the first convolution output
        self.conv2 = nn.Conv2d(
            in_channels=16,
            out_channels=32,
            kernel_size=3,
            stride=1,
            padding=1
        )

        # Converts 1568 extracted features into 128 learned features
        self.fc1 = nn.Linear(32 * 7 * 7, 128)

        # Produces prediction scores for our 58 character classes
        self.fc2 = nn.Linear(128, 58)

    
    # Defines how an input image passes through the CNN
    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.pool(x)

        x = self.conv2(x)
        x = F.relu(x)
        x = self.pool(x)

        # Converts feature maps into a one-dimensional feature vector
        x = torch.flatten(x, start_dim=1)

        # Learns higher-level combinations of extracted features
        x = F.relu(self.fc1(x))

        # Produces scores for all 58 character classes
        x = self.fc2(x)

        return x

