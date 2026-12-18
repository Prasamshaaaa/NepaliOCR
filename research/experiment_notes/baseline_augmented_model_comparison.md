# Experiment 04: Baseline and Augmented Model Comparison

## 1. Objective
Investigate prediction differences between the baseline CNN and the augmented CNN on identical test images.

## 2. Experimental Setup
- Baseline model: nepali_cnn.pth
- Augmented model: nepali_cnn_augmented.pth
- Test samples: 2,320
- Target characters: औ, ब, छ
- Evaluation: Identical test images for both models.

## 3. Model Comparison

| Character | Baseline Correct | Augmented Correct | Both Correct | Both Wrong |
|---|---:|---:|---:|---:|
| औ | 28 | 24 | 21 | 9 |
| ब | 33 | 27 | 23 | 3 |
| छ | 31 | 25 | 21 | 5 |

## 4. Baseline-Only Correct Predictions

| Actual Character | Count |
|---|---:|
| औ | 7 |
| ब | 10 |
| छ | 10 |

## 5. Augmented Model Error Destinations

| Actual | Predicted | Count |
|---|---|---:|
| औ | ओ | 7 |
| ब | व | 8 |
| ब | ज्ञ | 1 |
| ब | ल | 1 |
| छ | ६ | 4 |
| छ | द | 4 |
| छ | घ | 2 |

## 6. Observations
- The baseline correctly recognized more samples for all three investigated characters.
- औ errors were concentrated in the ओ class.
- ब errors were predominantly associated with व.
- छ errors were distributed across multiple classes.
- The comparison identifies prediction changes but does not establish which augmentation transformation caused them.

## 7. Limitations
- Only three character classes were investigated.
- The existing test set has been reused in earlier experiments.
- No controlled ablation experiment has yet isolated individual augmentation transformations.
- Writer-independent generalization remains unverified.

## 8. Conclusion
The comparison shows that the combined augmentation strategy changed predictions differently across character classes. Although overall accuracy improved in the initial augmentation experiment, performance declined for औ, ब and छ.

## 9. Next Experiment
Conduct controlled experiments using rotation-only and translation-only augmentation to investigate their individual effects.
