### Independent Verification of the GitHub Dataset

The nested ZIP archive from the GitHub repository was inspected directly using Python's `zipfile` module.

Verified results:

- Training images: 9,280
- Testing images: 2,320
- Total images: 11,600
- Distinct class folders: 58
- Training samples per class: 160
- Testing samples per class: 40

The ZIP archive does not set the UTF-8 filename flag. Its folder names were correctly recovered by interpreting the CP437-decoded filename strings as UTF-8.

All 58 class labels were recovered successfully.

The writer independence of this dataset's train/test split has not been established.

### Original Dataset Metadata Investigation

The original Kaggle dataset's `labels.csv` was inspected.

It contains four fields:
- Class
- Label
- Devanagari Label
- Phonetics

The file organizes 58 labels into three categories:
- 10 numerals
- 12 vowels
- 36 consonants

The CSV does not contain writer identifiers, contributor identifiers, or image-to-writer mappings.

Therefore, writer-level train/test separation cannot be established using this metadata file alone.

### Verification Against the Original 2012 Dissertation

The original dissertation by Ashok Kumar Pant reports the following dataset composition:

- Consonants: 7,380 images, 36 classes, 45 writers.
- Vowels: 2,652 images, 12 classes, 44 writers.
- Numerals: 2,880 images, 10 classes, 45 writers.

The collection procedure involved collecting handwritten samples on A4 paper, scanning the documents, cropping individual characters, and organizing them into class-wise directories.

The dissertation describes randomly selecting training, validation, and testing samples from each dataset.

It does not document writer-independent splitting or explain whether filename prefixes represent individual writer identities.

Consequently, writer identities and writer-independent evaluation cannot be reliably reconstructed from the available documentation.