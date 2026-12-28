from evaluation.ocr_metrics import (
    levenshtein_distance,
    character_error_rate,
    word_error_rate
)

reference = "नेपाल सुन्दर देश हो"
hypothesis = "नेपाल राम्रो देश हो"

print("Reference:", reference)
print("Hypothesis:", hypothesis)

print("\nEdit distance:", levenshtein_distance(
    reference.split(),
    hypothesis.split()
))

print("CER:", character_error_rate(reference, hypothesis))
print("WER:", word_error_rate(reference, hypothesis))

# Basic validation
assert character_error_rate("नेपाल", "नेपाल") == 0.0
assert word_error_rate("नेपाल देश", "नेपाल देश") == 0.0
assert word_error_rate("नेपाल देश", "भारत देश") == 0.5

print("\nAll OCR metric tests passed!")