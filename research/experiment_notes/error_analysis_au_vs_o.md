# Experiment 02: Visual Analysis of औ → ओ Classification Errors

## 1. Objective
Investigate why the baseline CNN frequently misclassifies handwritten औ as ओ.

## 2. Experimental Setup
- Model: Trained NepaliCNN baseline
- Dataset: Nepali handwritten character dataset
- Test samples: 2,320
- Image resolution: 28 × 28 pixels
- Number of classes: 58

## 3. Quantitative Findings
- Total misclassified images: 323
- Actual औ samples: 40
- Correctly classified औ: 28 (70%)
- औ predicted as ओ: 11 (27.5%)
- औ predicted as other classes: 1 (2.5%)

## 4. Visual Observations
The misclassified and correctly classified samples were displayed and compared.

Observations:
- Handwriting styles vary considerably.
- Stroke shapes and character proportions differ across samples.
- Some handwritten strokes appear thick or overlapping.
- The low image resolution may make subtle character differences difficult to distinguish.

These are preliminary observations, not confirmed causes of the classification errors.

## 5. Limitations
- Only one confusion pair was investigated.
- Visual inspection is qualitative.
- The effect of image resolution and handwriting variation has not yet been experimentally established.

## 6. Conclusion
The baseline CNN shows difficulty distinguishing some handwritten औ and ओ samples. Further experiments are needed to investigate whether data augmentation, image resolution, or architectural changes can improve recognition.

## 7. Next Step
Investigate data augmentation and evaluate its effect on handwritten character classification.
