# Experiment 06: Translation-Only Data Augmentation

## 1. Objective

Investigate the effect of positional translation on Nepali handwritten character recognition by applying translation without rotation.

## 2. Experimental Setup

- Dataset: Nepali Handwritten Characters Dataset
- Training samples: 9,280
- Test samples: 2,320
- Character classes: 58
- Image dimensions: 28 × 28 grayscale
- Architecture: NepaliCNN
- Optimizer: Adam
- Learning rate: 0.001
- Loss function: CrossEntropyLoss
- Batch size: 32
- Epochs: 10
- Execution device: CPU

### Training augmentation

- Grayscale conversion
- RandomAffine with degrees=0 and translate=(0.05, 0.05)
- Tensor conversion

Rotation was disabled. Test images were not augmented.

## 3. Overall Results

| Metric | Result |
|---|---:|
| Test accuracy | 87.80% |
| Final training loss | 0.3971 |
| Epochs | 10 |

## 4. Per-Character Accuracy

| Character | Accuracy |
|---|---:|
| अ | 77.50% |
| अं | 100.00% |
| अः | 97.50% |
| आ | 100.00% |
| इ | 80.00% |
| ई | 95.00% |
| उ | 87.50% |
| ऊ | 90.00% |
| ए | 90.00% |
| ऐ | 97.50% |
| ओ | 95.00% |
| औ | 82.50% |
| क | 87.50% |
| क्ष | 85.00% |
| ख | 100.00% |
| ग | 87.50% |
| घ | 85.00% |
| ङ | 85.00% |
| च | 95.00% |
| छ | 97.50% |
| ज | 87.50% |
| ज्ञ | 92.50% |
| झ | 57.50% |
| ञ | 80.00% |
| ट | 100.00% |
| ठ | 90.00% |
| ड | 77.50% |
| ढ | 92.50% |
| ण | 90.00% |
| त | 77.50% |
| त्र | 80.00% |
| थ | 50.00% |
| द | 90.00% |
| ध | 90.00% |
| न | 90.00% |
| प | 82.50% |
| फ | 97.50% |
| ब | 87.50% |
| भ | 85.00% |
| म | 85.00% |
| य | 70.00% |
| र | 92.50% |
| ल | 92.50% |
| व | 85.00% |
| श | 92.50% |
| ष | 75.00% |
| स | 80.00% |
| ह | 77.50% |
| ० | 95.00% |
| १ | 100.00% |
| २ | 87.50% |
| ३ | 95.00% |
| ४ | 90.00% |
| ५ | 80.00% |
| ६ | 97.50% |
| ७ | 90.00% |
| ८ | 100.00% |
| ९ | 95.00% |

## 5. Comparison with Previous Experiments

| Experiment | Test Accuracy |
|---|---:|
| Baseline CNN | 86.08% |
| Rotation only | 87.03% |
| Rotation + Translation | 87.59% |
| Translation only | 87.80% |

### Selected Character Comparison

| Character | Baseline | Rotation Only | Translation Only | Combined |
|---|---:|---:|---:|---:|
| औ | 70.00% | 87.50% | 82.50% | 60.00% |
| ब | 82.50% | 80.00% | 87.50% | 67.50% |
| छ | 77.50% | 65.00% | 97.50% | 62.50% |

## 6. Observations

1. Translation-only augmentation achieved the highest overall test accuracy among the four experiments conducted so far.
2. छ achieved 97.50% accuracy, compared with 77.50% for the baseline.
3. ब achieved 87.50%, compared with 82.50% for the baseline.
4. औ achieved 82.50%, below the rotation-only result of 87.50%.
5. झ and थ remain challenging, with accuracies of 57.50% and 50.00%.
6. The results indicate that augmentation performance varies across character classes.

## 7. Limitations

- Each character has only 40 test samples.
- The same test set has been reused across experiments.
- Model initialization and training randomness may affect the results.
- Writer-independent evaluation has not been established.
- The dataset contains isolated characters rather than complete words or documents.
- These experiments do not establish that a particular transformation caused the observed performance differences.

## 8. Conclusion

Translation-only augmentation achieved 87.80% test accuracy, the highest result among the experiments conducted so far.

It showed particularly strong results for ब and छ, while rotation-only augmentation performed better for औ.

These findings suggest that different augmentation strategies may benefit different character classes. Further controlled experiments and independent evaluation are necessary before drawing definitive conclusions.

## 9. Next Steps

Consolidate the results of all augmentation experiments, inspect prediction errors for difficult characters, and establish a more reliable validation strategy before further model optimization.
