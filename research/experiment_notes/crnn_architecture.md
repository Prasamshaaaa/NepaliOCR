
# CRNN Architecture – Nepali OCR

## Objective
Build a line-level Nepali OCR model using a
Convolutional Recurrent Neural Network (CRNN).

## Architecture
- CNN: Extracts visual features from input images.
- BiLSTM: Learns sequential context in both directions.
- Linear classifier: Predicts character scores at each time step.
- CTC: Will be used for sequence training and decoding.

## Input
- Image size: 160 × 700
- Channels: 1 (grayscale)

## CNN Output
- Feature-map height: 20
- Sequence length: 175

## Model Test
- Test input: (1, 1, 160, 700)
- Test output: (175, 1, 72)
- Result: Passed

## Notes
- 72 output classes are temporary.
- Actual vocabulary will be determined from the training dataset.
- Training will use CPU in the current environment.


## Character Vocabulary

- Vocabulary classes: 73
- Unique training characters: 71
- CTC blank token ID: 0
- Unknown token ID: 1
- Unicode normalization: NFC
- Encoding/decoding test: Passed
- Original and decoded text: Match


## OCR Data Loader Integration

- Training images: 5,000
- Testing images: 1,000
- Image dimensions: 160 × 700
- Batch size tested: 2
- Labels converted to numeric character IDs.
- Label lengths generated for CTC.
- Training vocabulary shared with test dataset.
- Nepali decoding test: Passed

## CTC Loss and Training Smoke Test

- CTC loss integration: Passed
- Model output shape: (175, batch_size, 73)
- CTC loss: Finite
- Training device: CPU
- Smoke-test epochs: 1
- Batch size: 2
- Batches processed: 2
- Final training loss: 14.8699
- Checkpoint saved: models/ocr/crnn_epoch_1.pth
- Training script execution: Successful

Note: This was a limited smoke test to verify the complete
training pipeline. It was not a full training run.

## CTC Greedy Decoder

- CTC greedy decoder implemented: Passed
- Argmax prediction: Tested
- Blank token removal: Passed
- Consecutive repeated token removal: Passed
- Nepali character decoding: Passed
- Test input: नेपाल
- Expected output: नेपाल
- Actual output: नेपाल

## OCR Evaluation Metrics

Implemented:
- Levenshtein edit distance
- Character Error Rate (CER)
- Word Error Rate (WER)

Test results:
- Identical text CER: 0.0
- Identical text WER: 0.0
- Sample CER: 0.2632
- Sample WER: 0.25
- Word substitution test: Passed
- All metric tests: Passed

Note: These are metric implementation tests using sample
text, not actual model evaluation results.

## First Full Test-Set Evaluation

- Test samples evaluated: 1,000
- Checkpoint: crnn_epoch_1.pth
- Training batches used: 2 (smoke test only)
- Average CER: 0.9939
- Average WER: 0.9992

Conclusion:
The evaluation pipeline successfully processed the complete test
set. Recognition performance is currently very poor because the
checkpoint was trained on only four images. Full training is
required before drawing conclusions about model performance.