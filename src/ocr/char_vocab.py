
import unicodedata


class NepaliCharVocab:

    def __init__(self, texts):
        # Normalize text and collect unique characters
        characters = set()

        for text in texts:
            text = unicodedata.normalize("NFC", text)
            characters.update(text)

        # CTC blank must have ID 0
        self.blank_token = "<BLANK>"
        self.unk_token = "<UNK>"

        self.char_to_id = {
            self.blank_token: 0,
            self.unk_token: 1,
        }

        # Assign IDs to Nepali characters
        for index, char in enumerate(sorted(characters), start=2):
            self.char_to_id[char] = index

        self.id_to_char = {
            index: char
            for char, index in self.char_to_id.items()
        }

    def encode(self, text):
        text = unicodedata.normalize("NFC", text)

        return [
            self.char_to_id.get(char, self.char_to_id[self.unk_token])
            for char in text
        ]

    def decode(self, ids):
        characters = []

        for index in ids:
            if index == 0 or index == 1:
                continue

            characters.append(self.id_to_char[index])

        return "".join(characters)

    def __len__(self):
        return len(self.char_to_id)
