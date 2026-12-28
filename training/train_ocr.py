
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
import torch.optim as optim

from src.ocr.crnn_model import NepaliCRNN
from training.ocr_data_loader import get_ocr_data_loaders


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Training device:", device, flush=True)

    train_loader, test_loader, vocab = get_ocr_data_loaders(batch_size=2)
    print("Vocabulary classes:", len(vocab), flush=True)

    model = NepaliCRNN(num_classes=len(vocab)).to(device)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = optim.Adam(model.parameters(), lr=0.0001)

    checkpoint_dir = Path("models/ocr")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    progress_path = checkpoint_dir / "crnn_progress.pth"

    epochs = 1
    start_epoch = 0
    start_batch = 0
    total_loss = 0.0
    processed_batches = 0

    if progress_path.exists():
        checkpoint = torch.load(progress_path, map_location=device)

        if checkpoint["vocab"] != vocab.char_to_id:
            raise ValueError("Checkpoint vocabulary does not match.")

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        start_epoch = checkpoint["epoch"] - 1
        start_batch = checkpoint["batch"]
        total_loss = checkpoint.get("total_loss", 0.0)
        processed_batches = checkpoint.get("processed_batches", start_batch)

        print(
            f"Resuming from epoch {start_epoch + 1}, "
            f"batch {start_batch + 1}",
            flush=True
        )

    for epoch in range(start_epoch, epochs):
        model.train()

        for batch_index, (images, labels, label_lengths) in enumerate(train_loader):

            if epoch == start_epoch and batch_index < start_batch:
                continue

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            log_probs = outputs.log_softmax(2)

            input_lengths = torch.full(
                (images.size(0),),
                outputs.size(0),
                dtype=torch.long
            )

            loss = criterion(
                log_probs,
                labels,
                input_lengths,
                label_lengths
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5)
            optimizer.step()

            total_loss += loss.item()
            processed_batches += 1

            if (batch_index + 1) % 50 == 0:
                print(
                    f"Epoch {epoch + 1} | "
                    f"Batch {batch_index + 1}/{len(train_loader)} | "
                    f"Loss: {loss.item():.4f}",
                    flush=True
                )

            if (batch_index + 1) % 100 == 0:
                torch.save({
                    "epoch": epoch + 1,
                    "batch": batch_index + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "vocab": vocab.char_to_id,
                    "loss": loss.item(),
                    "total_loss": total_loss,
                    "processed_batches": processed_batches,
                }, progress_path)

                print("Progress checkpoint saved.", flush=True)

        average_loss = total_loss / max(processed_batches, 1)

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Training Loss: {average_loss:.4f}",
            flush=True
        )

        checkpoint_path = checkpoint_dir / f"crnn_full_epoch_{epoch + 1}.pth"

        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "vocab": vocab.char_to_id,
            "loss": average_loss,
        }, checkpoint_path)

        print("Checkpoint saved:", checkpoint_path, flush=True)

        if progress_path.exists():
            progress_path.unlink()

    print("\nOCR training completed.", flush=True)


if __name__ == "__main__":
    train()
