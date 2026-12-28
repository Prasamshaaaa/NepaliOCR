import torch.nn as nn


class NepaliCRNN(nn.Module):

    def __init__(self, num_classes, hidden_size=128):
        super(NepaliCRNN, self).__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),      # NEW: steadies training
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),      # NEW
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),     # NEW
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),

            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        self.rnn = nn.LSTM(
            input_size=128 * 5,      # CHANGED: 128 channels x 5 height rows
            hidden_size=hidden_size,
            num_layers=1,
            bidirectional=True,
            dropout=0.0
        )

        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, images):

        features = self.cnn(images)                       # (batch, 128, 20, 175)

        # CHANGED: keep 5 height rows instead of averaging them all into 1
        features = nn.functional.adaptive_avg_pool2d(
            features, (5, features.size(3))
        )                                                 # (batch, 128, 5, 175)
        features = features.flatten(1, 2)                 # (batch, 640, 175)
        features = features.permute(2, 0, 1)              # (175, batch, 640)

        sequence, _ = self.rnn(features)

        output = self.classifier(sequence)

        return output