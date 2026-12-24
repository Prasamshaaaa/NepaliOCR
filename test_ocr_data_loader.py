
from training.ocr_data_loader import get_ocr_data_loaders

train_loader, test_loader, vocab = get_ocr_data_loaders(
    batch_size=2
)

images, labels, label_lengths = next(iter(train_loader))

print("Image batch shape:", images.shape)
print("Encoded labels:", labels)
print("Label lengths:", label_lengths)

print("\nVocabulary classes:", len(vocab))
print("Training samples:", len(train_loader.dataset))
print("Testing samples:", len(test_loader.dataset))

# Decode the first label to verify it
first_length = label_lengths[0].item()
first_label = labels[:first_length].tolist()

print("\nDecoded first label:")
print(vocab.decode(first_label))
