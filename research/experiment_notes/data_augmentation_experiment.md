# Experiment 03: Effect of Data Augmentation on Nepali Character Recognition

## 1. Objective
Evaluate whether data augmentation improves handwritten Nepali character classification.

## 2. Experimental Setup
- Model: NepaliCNN
- Dataset: 11,600 handwritten character images
- Classes: 58
- Image resolution: 28 × 28 grayscale
- Batch size: 32
- Epochs: 10
- Optimizer: Adam
- Learning rate: 0.001
- Loss function: CrossEntropyLoss

## 3. Augmentation Techniques
- Random rotation: ±10 degrees
- Random translation: 5% horizontally and vertically

## 4. Overall Results

| Metric | Baseline | Augmented |
|---|---:|---:|
| Test accuracy | 86.08% | 87.59% |
| Final training loss | 0.1168 | 0.4539 |

The augmented model improved overall test accuracy by 1.51 percentage points.

## 5. Per-Character Findings

| Character | Baseline | Augmented |
|---|---:|---:|
| औ | 70% | 60% |
| ओ | 97.5% | 97.5% |
| ब | 82.5% | 67.5% |
| व | 80% | 87.5% |
| छ | 77.5% | 62.5% |
| द | 85% | 95% |

## 6. Major Confusion Pairs

| Actual | Predicted | Errors |
|---|---|---:|
| औ | ओ | 14 |
| ब | व | 10 |
| छ | द | 6 |
| ५ | २ | 4 |
| य | थ | 4 |

## 7. Observations
- Data augmentation improved overall accuracy.
- Performance varied across individual character classes.
- Some classes experienced reduced accuracy.
- औ → ओ confusion increased from 11 to 14 errors.
- The higher training loss may reflect the additional difficulty introduced by random transformations.

## 8. Limitations
- Only one augmentation configuration was tested.
- The test set contains only 40 images per character.
- Writer-independent generalization has not been established.
- The same test set was used in previous experiments, so results should be treated as exploratory rather than independent final evaluation.
- No validation set was used for model selection.

## 9. Conclusion
The initial augmentation experiment improved overall test accuracy from 86.08% to 87.59%. However, improvements were not consistent across all character classes.

Further experiments are needed to investigate augmentation strategies that preserve important Devanagari character features.

## 10. Next Experiment
Investigate alternative augmentation strengths and evaluate their effects on per-character recognition performance.
