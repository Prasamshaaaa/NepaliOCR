
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
import torch.optim as optim

from src.ocr.crnn_model import NepaliCRNN
from training.ocr_data_loader import get_ocr_data_loaders


def train():

    # Use CPU or GPU automatically
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Training device:", device)

    # Load datasets and vocabulary
    train_loader, test_loader, vocab = get_ocr_data_loaders(
        batch_size=2
    )

    print("Vocabulary classes:", len(vocab))

    # Initialize model
    model = NepaliCRNN(
        num_classes=len(vocab)
    ).to(device)

    # CTC loss
    criterion = nn.CTCLoss(
        blank=0,
        zero_infinity=True
    )

    # Optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=0.0001
    )

    epochs = 1

    # Checkpoint directory
    checkpoint_dir = Path("models/ocr")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):

        model.train()
        total_loss = 0.0

        for batch_index, (images, labels, label_lengths) in enumerate(train_loader):

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            # Forward pass
            outputs = model(images)

            # Log probabilities for CTC
            log_probs = outputs.log_softmax(2)

            # Calculate input lengths
            input_lengths = torch.full(
                (images.size(0),),
                outputs.size(0),
                dtype=torch.long,
                device="cpu"
             )

            # Calculate loss
            loss = criterion(
                log_probs,
                labels,
                input_lengths,
                label_lengths
            )

            # Backpropagation
            loss.backward()

            # Prevent excessively large gradients
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5
            )

            optimizer.step()
            total_loss += loss.item()

            if batch_index == 1:
                break

        average_loss = total_loss / (batch_index + 1)

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Training Loss: {average_loss:.4f}"
        )

        # Save checkpoint after each epoch
        checkpoint_path = (
            checkpoint_dir / f"crnn_epoch_{epoch + 1}.pth"
        )

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "vocab": vocab.char_to_id,
                "loss": average_loss,
            },
            checkpoint_path
        )

        print("Checkpoint saved:", checkpoint_path)

    print("\nOCR training completed.")


if __name__ == "__main__":
    train()
