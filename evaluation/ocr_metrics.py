def levenshtein_distance(reference, hypothesis):
    """
    Calculate the minimum number of insertions,
    deletions, and substitutions needed to transform
    the reference text into the hypothesis text.
    """

    rows = len(reference) + 1
    cols = len(hypothesis) + 1

    dp = [[0] * cols for _ in range(rows)]

    for i in range(rows):
        dp[i][0] = i

    for j in range(cols):
        dp[0][j] = j

    for i in range(1, rows):
        for j in range(1, cols):

            if reference[i - 1] == hypothesis[j - 1]:
                cost = 0
            else:
                cost = 1

            dp[i][j] = min(
                dp[i - 1][j] + 1,       # Deletion
                dp[i][j - 1] + 1,       # Insertion
                dp[i - 1][j - 1] + cost # Substitution
            )

    return dp[-1][-1]


def character_error_rate(reference, hypothesis):
    """
    Calculate Character Error Rate (CER).

    CER = Edit Distance / Number of Reference Characters
    """

    if len(reference) == 0:
        return 0.0 if len(hypothesis) == 0 else float("inf")

    distance = levenshtein_distance(reference, hypothesis)

    return distance / len(reference)

def word_error_rate(reference, hypothesis):
    """
    Calculate Word Error Rate (WER).
    """

    reference_words = reference.split()
    hypothesis_words = hypothesis.split()

    if len(reference_words) == 0:
        return 0.0 if len(hypothesis_words) == 0 else float("inf")

    distance = levenshtein_distance(
        reference_words,
        hypothesis_words
    )

    return distance / len(reference_words)