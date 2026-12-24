
import torch
import torch.nn as nn

from src.ocr.crnn_model import NepaliCRNN
from training.ocr_data_loader import get_ocr_data_loaders

# Load one small batch
train_loader, _, vocab = get_ocr_data_loaders(batch_size=2)

images, labels, label_lengths = next(iter(train_loader))

# Create the CRNN
model = NepaliCRNN(num_classes=len(vocab))

# Generate predictions
logits = model(images)

# Convert predictions to log probabilities
log_probs = logits.log_softmax(2)

# CTC input lengths
input_lengths = torch.full(
    (images.size(0),),
    logits.size(0),
    dtype=torch.long
)

# Calculate CTC loss
ctc_loss = nn.CTCLoss(
    blank=0,
    zero_infinity=True
)

loss = ctc_loss(
    log_probs,
    labels,
    input_lengths,
    label_lengths
)

print("Model output shape:", logits.shape)
print("Input lengths:", input_lengths)
print("Target lengths:", label_lengths)
print("CTC loss:", loss.item())
print("Loss is finite:", torch.isfinite(loss).item())
