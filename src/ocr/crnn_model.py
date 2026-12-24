
import torch
import torch.nn as nn


class NepaliCRNN(nn.Module):
    """
    CNN-BiLSTM model for Nepali line-level OCR.

    Input shape:  (batch, 1, 160, 700)
    Output shape: (sequence_length, batch, num_classes)
    """

    def __init__(self, num_classes, hidden_size=256):
        super(NepaliCRNN, self).__init__()

        # CNN: Extract visual features from text images
        
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),

            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        # BiLSTM: Learn sequential relationships
        self.rnn = nn.LSTM(
            input_size=256,
            hidden_size=hidden_size,
            num_layers=2,
            bidirectional=True,
            dropout=0.2
        )

        # Predict character probabilities, including CTC blank
        self.classifier = nn.Linear(
            hidden_size * 2,
            num_classes
        )

    def forward(self, images):

        # Extract image features
        features = self.cnn(images)

        # Reduce feature-map height
        features = features.mean(dim=2)

        # Convert to sequence format
        features = features.permute(2, 0, 1)

        # Process sequence using BiLSTM
        sequence, _ = self.rnn(features)

        # Generate character predictions
        output = self.classifier(sequence)

        return output
