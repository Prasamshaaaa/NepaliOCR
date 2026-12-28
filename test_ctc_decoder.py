import torch

from src.ocr.char_vocab import NepaliCharVocab
from src.ocr.ctc_decoder import ctc_greedy_decode


# Create a small test vocabulary
texts = ["नेपाल", "नेपाली"]
vocab = NepaliCharVocab(texts)

# Get character IDs
nepal_ids = vocab.encode("नेपाल")

# Simulate CTC predictions:
# N, N, blank, e, e, p, blank, a, l
prediction_ids = [
    nepal_ids[0],
    nepal_ids[0],
    0,
    nepal_ids[1],
    nepal_ids[1],
    nepal_ids[2],
    0,
    nepal_ids[3],
    nepal_ids[4],
]

# Create log probabilities with shape (sequence_length, batch_size, classes)
log_probs = torch.full(
    (len(prediction_ids), 1, len(vocab)),
    fill_value=-10.0
)

for step, token_id in enumerate(prediction_ids):
    log_probs[step, 0, token_id] = 0.0

# Decode
decoded_texts = ctc_greedy_decode(log_probs, vocab)

print("Expected text:", "नेपाल")
print("Decoded text:", decoded_texts[0])
print("Test passed:", decoded_texts[0] == "नेपाल")