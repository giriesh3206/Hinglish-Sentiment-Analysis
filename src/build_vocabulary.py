from pathlib import Path
from collections import Counter
import json

import pandas as pd

from tokenizer import WordTokenizer


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

BASE_DIR = (
    Path(__file__).resolve().parent.parent
)

DATA_PATH = (
    BASE_DIR
    / "data"
    / "train.csv"
)

MODEL_DIR = (
    BASE_DIR
    / "models"
)

VOCAB_PATH = (
    MODEL_DIR
    / "vocabulary.json"
)


# --------------------------------------------------
# 2. LOAD TRAINING DATA
# --------------------------------------------------

train_df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("TRAINING DATA")
print("=" * 60)

print(
    "Number of training samples:",
    len(train_df)
)


# --------------------------------------------------
# 3. CREATE TOKENIZER
# --------------------------------------------------

MIN_FREQUENCY = 2

tokenizer = WordTokenizer(
    min_frequency=MIN_FREQUENCY
)


# --------------------------------------------------
# 4. BUILD VOCABULARY
# --------------------------------------------------

tokenizer.fit(
    train_df["text"].astype(str).tolist()
)


# --------------------------------------------------
# 5. DISPLAY VOCABULARY INFORMATION
# --------------------------------------------------

print("\n" + "=" * 60)
print("VOCABULARY")
print("=" * 60)

print(
    "Vocabulary size:",
    len(tokenizer)
)


# --------------------------------------------------
# 6. WORD FREQUENCY ANALYSIS
# --------------------------------------------------

counter = Counter()

for text in train_df["text"].astype(str):

    counter.update(
        text.split()
    )


frequency_distribution = Counter(
    counter.values()
)

print("\n" + "=" * 60)
print("WORD FREQUENCY ANALYSIS")
print("=" * 60)

print(
    "Words appearing once:",
    frequency_distribution.get(1, 0)
)

print(
    "Words appearing twice:",
    frequency_distribution.get(2, 0)
)

print(
    "Words appearing 3 times:",
    frequency_distribution.get(3, 0)
)

print(
    "Words appearing 4+ times:",
    sum(
        count
        for frequency, count
        in frequency_distribution.items()
        if frequency >= 4
    )
)


# --------------------------------------------------
# 7. SHOW FIRST 50 VOCABULARY ITEMS
# --------------------------------------------------

print("\n" + "=" * 60)
print("FIRST 50 VOCABULARY ITEMS")
print("=" * 60)

for word, word_id in list(
    tokenizer.word_to_id.items()
)[:50]:

    print(
        f"{word_id}: {word}"
    )


# --------------------------------------------------
# 8. ENCODE REAL TRAINING SENTENCES
# --------------------------------------------------

print("\n" + "=" * 60)
print("ENCODING EXAMPLES")
print("=" * 60)

for text in train_df["text"].head(5):

    text = str(text)

    encoded = tokenizer.encode(
        text
    )

    print("\nOriginal:")
    print(text)

    print("\nEncoded:")
    print(encoded)


# --------------------------------------------------
# 9. UNKNOWN TOKEN ANALYSIS
# --------------------------------------------------

unknown_count = 0
total_tokens = 0

for text in train_df["text"].astype(str):

    encoded = tokenizer.encode(
        text
    )

    total_tokens += len(encoded)

    unknown_count += encoded.count(
        tokenizer.unk_id
    )


print("\n" + "=" * 60)
print("UNKNOWN TOKEN ANALYSIS")
print("=" * 60)

print(
    "Total tokens:",
    total_tokens
)

print(
    "Unknown tokens:",
    unknown_count
)

if total_tokens > 0:

    unknown_rate = (
        unknown_count
        / total_tokens
    ) * 100

    print(
        f"Unknown token rate: "
        f"{unknown_rate:.2f}%"
    )


# --------------------------------------------------
# 10. SAVE VOCABULARY
# --------------------------------------------------

MODEL_DIR.mkdir(
    exist_ok=True
)

vocabulary_data = {

    "word_to_id":
        tokenizer.word_to_id,

    "id_to_word": {
        str(word_id): word
        for word_id, word
        in tokenizer.id_to_word.items()
    },

    "pad_token":
        tokenizer.pad_token,

    "unk_token":
        tokenizer.unk_token,

    "pad_id":
        tokenizer.pad_id,

    "unk_id":
        tokenizer.unk_id,

    "min_frequency":
        MIN_FREQUENCY,

    "vocab_size":
        len(tokenizer)
}


with open(
    VOCAB_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        vocabulary_data,
        file,
        ensure_ascii=False,
        indent=4
    )


# --------------------------------------------------
# 11. SAVE CONFIRMATION
# --------------------------------------------------

print("\n" + "=" * 60)
print("VOCABULARY SAVED")
print("=" * 60)

print(
    "Location:",
    VOCAB_PATH
)

print(
    "Vocabulary size:",
    len(tokenizer)
)