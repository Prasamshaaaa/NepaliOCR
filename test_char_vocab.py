
from datasets import load_dataset
from src.ocr.char_vocab import NepaliCharVocab

# Load actual training transcriptions
dataset = load_dataset("prashant0919/nepali-synthetic-ocr-lines")

texts = dataset["train"]["text"]

# Build vocabulary
vocab = NepaliCharVocab(texts)

# Select one real Nepali sentence
sample_text = texts[0]

# Encode and decode
encoded = vocab.encode(sample_text)
decoded = vocab.decode(encoded)

print("Original text:", sample_text)
print("Encoded text:", encoded)
print("Decoded text:", decoded)

print("\nTotal vocabulary classes:", len(vocab))
print("CTC blank ID:", vocab.char_to_id["<BLANK>"])
print("Unknown token ID:", vocab.char_to_id["<UNK>"])

print("\nEncoding and decoding match:", sample_text == decoded)
