def ctc_greedy_decode(log_probs, vocab):
    """
    Decode CTC model predictions using greedy decoding.

    Args:
        log_probs: Model log probabilities with shape
                   (sequence_length, batch_size, num_classes)
        vocab: NepaliCharVocab object

    Returns:
        List of decoded text strings, one per image.
    """

    # Select the most probable character at each time step
    predictions = log_probs.argmax(dim=2)

    decoded_texts = []

    # Process each image in the batch
    for prediction in predictions.permute(1, 0):

        characters = []
        previous_id = None

        for token_id in prediction.tolist():

            # Remove repeated consecutive tokens and blank tokens
            if token_id != previous_id and token_id != 0:
                characters.append(token_id)

            previous_id = token_id

        # Convert character IDs into Nepali text
        decoded_text = vocab.decode(characters)
        decoded_texts.append(decoded_text)

    return decoded_texts