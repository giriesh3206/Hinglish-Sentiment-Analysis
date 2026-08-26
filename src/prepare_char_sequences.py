from pathlib import Path

import pandas as pd

from char_tokenizer import CharacterTokenizer


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = BASE_DIR / "data" / "train.csv"
VAL_PATH = BASE_DIR / "data" / "validation.csv"
TEST_PATH = BASE_DIR / "data" / "test.csv"


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

train_df = pd.read_csv(TRAIN_PATH)
val_df = pd.read_csv(VAL_PATH)
test_df = pd.read_csv(TEST_PATH)


print("=" * 60)
print("CHARACTER DATASET")
print("=" * 60)

print(f"Training samples:   {len(train_df)}")
print(f"Validation samples: {len(val_df)}")
print(f"Test samples:       {len(test_df)}")


# --------------------------------------------------
# 3. BUILD CHARACTER VOCABULARY
# --------------------------------------------------

tokenizer = CharacterTokenizer(
    min_frequency=1
)

tokenizer.fit(
    train_df["text"].tolist()
)


print("\n" + "=" * 60)
print("CHARACTER VOCABULARY")
print("=" * 60)

print(
    f"Vocabulary size: {len(tokenizer)}"
)

print("\nVocabulary:")

for char, char_id in tokenizer.char_to_id.items():

    print(
        f"{char_id}: {repr(char)}"
    )


# --------------------------------------------------
# 4. CHARACTER LENGTH ANALYSIS
# --------------------------------------------------

train_lengths = train_df["text"].apply(
    len
)

print("\n" + "=" * 60)
print("CHARACTER LENGTH ANALYSIS")
print("=" * 60)

print(
    train_lengths.describe()
)


# --------------------------------------------------
# 5. SELECT MAXIMUM LENGTH
# --------------------------------------------------

# We use the 95th percentile instead of the
# absolute maximum so extremely long comments
# don't create unnecessarily large sequences.

MAX_LENGTH = int(
    train_lengths.quantile(0.95)
)

print(
    f"\nSelected maximum character length: "
    f"{MAX_LENGTH}"
)


# --------------------------------------------------
# 6. ENCODE + PAD
# --------------------------------------------------

def encode_and_pad(text):

    encoded = tokenizer.encode(text)

    # Truncate long sequences
    encoded = encoded[:MAX_LENGTH]

    # Pad short sequences
    if len(encoded) < MAX_LENGTH:

        encoded += [
            tokenizer.pad_id
        ] * (
            MAX_LENGTH - len(encoded)
        )

    return encoded


# --------------------------------------------------
# 7. PREPARE DATASET
# --------------------------------------------------

def prepare_dataset(df):

    sequences = []

    labels = []

    for _, row in df.iterrows():

        sequence = encode_and_pad(
            row["text"]
        )

        sequences.append(sequence)

        labels.append(
            int(row["label"])
        )

    return sequences, labels


train_sequences, train_labels = prepare_dataset(
    train_df
)

val_sequences, val_labels = prepare_dataset(
    val_df
)

test_sequences, test_labels = prepare_dataset(
    test_df
)


# --------------------------------------------------
# 8. SHOW EXAMPLES
# --------------------------------------------------

print("\n" + "=" * 60)
print("ENCODING + PADDING EXAMPLES")
print("=" * 60)

for i in range(
    min(5, len(train_df))
):

    text = train_df.iloc[i]["text"]

    encoded = tokenizer.encode(text)

    padded = encode_and_pad(text)

    print("\nOriginal:")
    print(text)

    print("\nOriginal character count:")
    print(len(text))

    print("\nEncoded:")
    print(encoded[:MAX_LENGTH])

    print("\nPadded sequence:")
    print(padded)


# --------------------------------------------------
# 9. FINAL SHAPES
# --------------------------------------------------

print("\n" + "=" * 60)
print("FINAL SEQUENCE SHAPES")
print("=" * 60)

print(
    f"Training:   {len(train_sequences)} x {MAX_LENGTH}"
)

print(
    f"Validation: {len(val_sequences)} x {MAX_LENGTH}"
)

print(
    f"Test:       {len(test_sequences)} x {MAX_LENGTH}"
)


# --------------------------------------------------
# 10. UNKNOWN CHARACTER ANALYSIS
# --------------------------------------------------

def unknown_rate(df):

    total = 0
    unknown = 0

    for text in df["text"]:

        for char in text:

            total += 1

            if char not in tokenizer.char_to_id:

                unknown += 1

    if total == 0:

        return 0

    return unknown / total


train_unknown = unknown_rate(train_df)
val_unknown = unknown_rate(val_df)
test_unknown = unknown_rate(test_df)


print("\n" + "=" * 60)
print("UNKNOWN CHARACTER ANALYSIS")
print("=" * 60)

print(
    f"Training:   {train_unknown:.2%}"
)

print(
    f"Validation: {val_unknown:.2%}"
)

print(
    f"Test:       {test_unknown:.2%}"
)


# --------------------------------------------------
# 11. SAVE SEQUENCES
# --------------------------------------------------

import torch


SEQUENCE_DIR = BASE_DIR / "data"

torch.save(
    {
        "sequences": train_sequences,
        "labels": train_labels
    },
    SEQUENCE_DIR / "char_train.pt"
)

torch.save(
    {
        "sequences": val_sequences,
        "labels": val_labels
    },
    SEQUENCE_DIR / "char_validation.pt"
)

torch.save(
    {
        "sequences": test_sequences,
        "labels": test_labels
    },
    SEQUENCE_DIR / "char_test.pt"
)


# --------------------------------------------------
# 12. SAVE TOKENIZER
# --------------------------------------------------

import json


tokenizer_data = {
    "char_to_id": tokenizer.char_to_id,
    "id_to_char": {
        str(key): value
        for key, value in tokenizer.id_to_char.items()
    },
    "max_length": MAX_LENGTH
}

with open(
    SEQUENCE_DIR / "char_tokenizer.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        tokenizer_data,
        file,
        ensure_ascii=False,
        indent=2
    )


# --------------------------------------------------
# 13. COMPLETE
# --------------------------------------------------

print("\n" + "=" * 60)
print("CHARACTER SEQUENCE PREPARATION COMPLETE")
print("=" * 60)

print("Saved:")

print(
    "data/char_train.pt"
)

print(
    "data/char_validation.pt"
)

print(
    "data/char_test.pt"
)

print(
    "data/char_tokenizer.json"
)