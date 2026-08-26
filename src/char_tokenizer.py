from collections import Counter


class CharacterTokenizer:

    def __init__(self, min_frequency=1):

        self.min_frequency = min_frequency

        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"

        self.pad_id = 0
        self.unk_id = 1

        self.char_to_id = {
            self.pad_token: self.pad_id,
            self.unk_token: self.unk_id
        }

        self.id_to_char = {
            self.pad_id: self.pad_token,
            self.unk_id: self.unk_token
        }


    # --------------------------------------------------
    # BUILD CHARACTER VOCABULARY
    # --------------------------------------------------

    def fit(self, texts):

        counter = Counter()

        for text in texts:

            for char in text:

                counter.update([char])


        for char, frequency in counter.items():

            if frequency >= self.min_frequency:

                new_id = len(self.char_to_id)

                self.char_to_id[char] = new_id

                self.id_to_char[new_id] = char


    # --------------------------------------------------
    # ENCODE TEXT
    # --------------------------------------------------

    def encode(self, text):

        return [
            self.char_to_id.get(
                char,
                self.unk_id
            )
            for char in text
        ]


    # --------------------------------------------------
    # DECODE IDS
    # --------------------------------------------------

    def decode(self, ids):

        return [
            self.id_to_char.get(
                char_id,
                self.unk_token
            )
            for char_id in ids
        ]


    def __len__(self):

        return len(self.char_to_id)


# --------------------------------------------------
# TEST
# --------------------------------------------------

if __name__ == "__main__":

    texts = [
        "ye movie bahut acchi hai",
        "service bahut bakwas hai",
        "ye movie acchi hai"
    ]

    tokenizer = CharacterTokenizer()

    tokenizer.fit(texts)

    print(
        "Vocabulary size:",
        len(tokenizer)
    )

    print("\nVocabulary:")

    print(tokenizer.char_to_id)


    test_text = "ye movie bahut acchi hai"

    encoded = tokenizer.encode(
        test_text
    )

    print("\nOriginal:")

    print(test_text)


    print("\nEncoded:")

    print(encoded)


    print("\nDecoded:")

    print(
        tokenizer.decode(encoded)
    )