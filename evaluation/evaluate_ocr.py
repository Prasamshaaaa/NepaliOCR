
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.ocr.crnn_model import NepaliCRNN
from src.ocr.ctc_decoder import ctc_greedy_decode
from training.ocr_data_loader import get_ocr_data_loaders
from evaluation.ocr_metrics import character_error_rate, word_error_rate


def evaluate():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    _, test_loader, vocab = get_ocr_data_loaders(batch_size=2)

    model = NepaliCRNN(
        num_classes=len(vocab)
    ).to(device)

    checkpoint_path = Path(
        "models/ocr/crnn_full_epoch_1.pth"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device
    )

    if checkpoint["vocab"] != vocab.char_to_id:
        raise ValueError("Checkpoint vocabulary does not match.")

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    total_cer = 0.0
    total_wer = 0.0
    total_samples = 0

    print("Starting OCR evaluation...", flush=True)
    print("Device:", device)
    print("Checkpoint:", checkpoint_path)

    with torch.no_grad():

        for batch_index, (images, labels, label_lengths) in enumerate(test_loader):

            images = images.to(device)

            outputs = model(images)
            log_probs = outputs.log_softmax(2)

            predictions = ctc_greedy_decode(
                log_probs,
                vocab
            )

            references = []
            offset = 0

            for length in label_lengths.tolist():
                label_ids = labels[offset:offset + length].tolist()
                references.append(vocab.decode(label_ids))
                offset += length

            for reference, prediction in zip(references, predictions):
                total_cer += character_error_rate(reference, prediction)
                total_wer += word_error_rate(reference, prediction)
                total_samples += 1

            if (batch_index + 1) % 50 == 0:
                print(
                    f"Evaluated {total_samples}/1000 samples",
                    flush=True
                )

    average_cer = total_cer / total_samples
    average_wer = total_wer / total_samples

    print("\nEvaluation Results")
    print("----------------------")
    print("Total test samples:", total_samples)
    print(f"Average CER: {average_cer:.4f}")
    print(f"Average WER: {average_wer:.4f}")

    print("\nOCR evaluation completed.")


if __name__ == "__main__":
    evaluate()
