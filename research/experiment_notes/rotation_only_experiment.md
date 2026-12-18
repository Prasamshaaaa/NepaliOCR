# Experiment 05: Rotation-Only Data Augmentation

## 1. Objective

Investigate the effect of rotation-only data augmentation on Nepali handwritten character recognition. The experiment isolates rotation from translation to better understand the contribution of individual augmentation operations.

## 2. Experimental Setup

- Dataset: Nepali Handwritten Characters Dataset
- Training samples: 9,280
- Test samples: 2,320
- Character classes: 58
- Image dimensions: 28 × 28 pixels
- Model: NepaliCNN
- Optimizer: Adam
- Learning rate: 0.001
- Loss function: CrossEntropyLoss
- Batch size: 32
- Training epochs: 10
- Execution device: CPU

### Training augmentation

- Grayscale conversion
- Random rotation within ±10 degrees
- Tensor conversion

Translation augmentation was removed. Test images were kept unchanged.

## 3. Overall Results

| Metric | Result |
|---|---:|
| Test accuracy | 87.03% |
| Final training loss | 0.3415 |
| Training epochs | 10 |

The training loss decreased consistently throughout the experiment.

## 4. Per-Character Results

| Character | Accuracy |
|---|---:|
| अ | 87.50% |
| अं | 97.50% |
| अः | 97.50% |
| आ | 97.50% |
| इ | 82.50% |
| ई | 95.00% |
| उ | 95.00% |
| ऊ | 92.50% |
| ए | 85.00% |
| ऐ | 95.00% |
| ओ | 92.50% |
| औ | 87.50% |
| क | 87.50% |
| क्ष | 80.00% |
| ख | 97.50% |
| ग | 97.50% |
| घ | 87.50% |
| ङ | 92.50% |
| च | 90.00% |
| छ | 65.00% |
| ज | 87.50% |
| ज्ञ | 82.50% |
| झ | 55.00% |
| ञ | 80.00% |
| ट | 97.50% |
| ठ | 90.00% |
| ड | 75.00% |
| ढ | 77.50% |
| ण | 95.00% |
| त | 77.50% |
| त्र | 80.00% |
| थ | 52.50% |
| द | 77.50% |
| ध | 87.50% |
| न | 90.00% |
| प | 77.50% |
| फ | 92.50% |
| ब | 80.00% |
| भ | 85.00% |
| म | 75.00% |
| य | 80.00% |
| र | 82.50% |
| ल | 95.00% |
| व | 77.50% |
| श | 87.50% |
| ष | 92.50% |
| स | 90.00% |
| ह | 97.50% |
| ० | 87.50% |
| १ | 100.00% |
| २ | 95.00% |
| ३ | 97.50% |
| ४ | 92.50% |
| ५ | 80.00% |
| ६ | 85.00% |
| ७ | 95.00% |
| ८ | 95.00% |
| ९ | 100.00% |

## 5. Comparison with Previous Experiments

| Character | Baseline | Rotation + Translation | Rotation Only |
|---|---:|---:|---:|
| औ | 70.00% | 60.00% | 87.50% |
| ब | 82.50% | 67.50% | 80.00% |
| छ | 77.50% | 62.50% | 65.00% |

Overall test accuracy comparison:

| Experiment | Accuracy |
|---|---:|
| Baseline CNN | 86.08% |
| Rotation + Translation | 87.59% |
| Rotation Only | 87.03% |

## 6. Observations

1. Rotation-only augmentation achieved 87.03% test accuracy, higher than the baseline result.
2. औ improved from 70.00% in the baseline to 87.50%.
3. ब achieved 80.00%, slightly below its baseline result of 82.50%.
4. छ achieved 65.00%, indicating that it remains challenging.
5. झ and थ had particularly low recognition accuracies of 55.00% and 52.50%, respectively.
6. Several numeral classes achieved high recognition accuracy.

These results suggest that augmentation effects vary across character classes. Rotation-only augmentation may be more beneficial for certain characters than combining rotation and translation.

## 7. Limitations

- Each character has only 40 test samples.
- The same test set has been reused across experiments.
- Training randomness and initialization may influence the results.
- Writer-independent evaluation has not been established.
- The dataset contains isolated characters rather than complete words or documents.
- The experiment does not establish that rotation alone caused the observed improvements.

## 8. Conclusion

Rotation-only augmentation achieved 87.03% test accuracy. It showed a notable improvement for औ compared with the baseline and combined augmentation experiments. However, performance varied across character classes.

Further controlled experiments are needed to investigate translation-only augmentation and other preprocessing strategies. Results should be treated as exploratory rather than definitive evidence of generalization.

## 9. Next Experiment

Conduct a translation-only augmentation experiment while keeping the CNN architecture, optimizer, learning rate, batch size, number of epochs, and test dataset unchanged.
