from collections import Counter


class WordTokenizer:

    def __init__(self, min_frequency=1):

        self.min_frequency = min_frequency

        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"

        self.pad_id = 0
        self.unk_id = 1

        self.word_to_id = {
            self.pad_token: self.pad_id,
            self.unk_token: self.unk_id
        }

        self.id_to_word = {
            self.pad_id: self.pad_token,
            self.unk_id: self.unk_token
        }

    def fit(self, texts):

        counter = Counter()

        for text in texts:

            text = str(text).lower()

            tokens = text.split()

            counter.update(tokens)

        for word, frequency in counter.items():

            if frequency >= self.min_frequency:

                new_id = len(self.word_to_id)

                self.word_to_id[word] = new_id
                self.id_to_word[new_id] = word

    def encode(self, text):

        text = str(text).lower()

        tokens = text.split()

        return [
            self.word_to_id.get(
                token,
                self.unk_id
            )
            for token in tokens
        ]

    def decode(self, ids):

        return [
            self.id_to_word.get(
                token_id,
                self.unk_token
            )
            for token_id in ids
        ]

    def __len__(self):

        return len(self.word_to_id)


if __name__ == "__main__":

    texts = [
        "ye movie bahut acchi hai",
        "service bahut bakwas hai",
        "ye movie acchi hai"
    ]

    tokenizer = WordTokenizer()

    tokenizer.fit(texts)

    print("Vocabulary size:", len(tokenizer))

    print("\nVocabulary:")
    print(tokenizer.word_to_id)

    test_text = "ye movie bahut acchi hai"

    encoded = tokenizer.encode(test_text)

    print("\nOriginal:")
    print(test_text)

    print("\nEncoded:")
    print(encoded)

    print("\nDecoded:")
    print(tokenizer.decode(encoded))