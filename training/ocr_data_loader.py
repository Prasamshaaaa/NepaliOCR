
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from datasets import load_dataset
from torchvision import transforms

from src.ocr.char_vocab import NepaliCharVocab


class NepaliOCRDataset(Dataset):

    def __init__(self, root_dir, split, vocab):
        self.root_dir = Path(root_dir)
        self.split = split
        self.vocab = vocab

        if split not in ("train", "test"):
            raise ValueError("split must be 'train' or 'test'")

        dataset = load_dataset(
            "prashant0919/nepali-synthetic-ocr-lines"
        )

        self.records = dataset[split]

        self.transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((160, 700)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):

        record = self.records[index]

        image_path = (
            self.root_dir
            / self.split
            / record["file_name"]
        )

        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)

        text = record["text"]
        label = self.vocab.encode(text)

        return image, torch.tensor(label, dtype=torch.long)


def ocr_collate_fn(batch):

    images, labels = zip(*batch)

    images = torch.stack(images)

    label_lengths = torch.tensor(
        [len(label) for label in labels],
        dtype=torch.long
    )

    labels = torch.cat(labels)

    return images, labels, label_lengths


def get_ocr_data_loaders(
    root_dir="datasets/nepali_synthetic_ocr",
    batch_size=8
):

    dataset = load_dataset(
        "prashant0919/nepali-synthetic-ocr-lines"
    )

    train_texts = dataset["train"]["text"]

    vocab = NepaliCharVocab(train_texts)

    train_dataset = NepaliOCRDataset(
        root_dir, "train", vocab
    )

    test_dataset = NepaliOCRDataset(
        root_dir, "test", vocab
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=ocr_collate_fn
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=ocr_collate_fn
    )

    return train_loader, test_loader, vocab
