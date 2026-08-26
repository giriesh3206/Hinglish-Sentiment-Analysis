from pathlib import Path

import pandas as pd

from tokenizer import WordTokenizer


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

DATA_DIR = (
    Path(__file__).resolve().parent.parent
    / "data"
)


TRAIN_PATH = DATA_DIR / "train.csv"
VAL_PATH = DATA_DIR / "validation.csv"
TEST_PATH = DATA_DIR / "test.csv"


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

train_df = pd.read_csv(TRAIN_PATH)
val_df = pd.read_csv(VAL_PATH)
test_df = pd.read_csv(TEST_PATH)


print("=" * 60)
print("DATASET LOADED")
print("=" * 60)

print("Training samples:", len(train_df))
print("Validation samples:", len(val_df))
print("Test samples:", len(test_df))


# --------------------------------------------------
# 3. CREATE TOKENIZER
# --------------------------------------------------

tokenizer = WordTokenizer(
    min_frequency=2
)


# --------------------------------------------------
# 4. BUILD VOCABULARY ONLY FROM TRAINING DATA
# --------------------------------------------------

tokenizer.fit(
    train_df["text"].tolist()
)


print("\n" + "=" * 60)
print("VOCABULARY")
print("=" * 60)

print("Vocabulary size:", len(tokenizer))


# --------------------------------------------------
# 5. ENCODE TEXT
# --------------------------------------------------

train_sequences = [
    tokenizer.encode(text)
    for text in train_df["text"]
]

val_sequences = [
    tokenizer.encode(text)
    for text in val_df["text"]
]

test_sequences = [
    tokenizer.encode(text)
    for text in test_df["text"]
]


# --------------------------------------------------
# 6. ANALYZE SEQUENCE LENGTHS
# --------------------------------------------------

train_lengths = [
    len(sequence)
    for sequence in train_sequences
]


print("\n" + "=" * 60)
print("SEQUENCE LENGTH ANALYSIS")
print("=" * 60)

length_series = pd.Series(train_lengths)

print(length_series.describe())


# --------------------------------------------------
# 7. CHOOSE MAXIMUM SEQUENCE LENGTH
# --------------------------------------------------

MAX_LENGTH = 30

print("\nSelected maximum sequence length:", MAX_LENGTH)


# --------------------------------------------------
# 8. PADDING FUNCTION
# --------------------------------------------------

def pad_sequence(sequence, max_length, pad_id=0):

    # If sequence is longer than max length,
    # truncate it.
    if len(sequence) > max_length:
        sequence = sequence[:max_length]

    # Calculate number of padding tokens needed
    padding_length = max_length - len(sequence)

    # Add padding to the end
    sequence = sequence + [pad_id] * padding_length

    return sequence


# --------------------------------------------------
# 9. PAD ALL DATASETS
# --------------------------------------------------

train_padded = [
    pad_sequence(sequence, MAX_LENGTH)
    for sequence in train_sequences
]

val_padded = [
    pad_sequence(sequence, MAX_LENGTH)
    for sequence in val_sequences
]

test_padded = [
    pad_sequence(sequence, MAX_LENGTH)
    for sequence in test_sequences
]


# --------------------------------------------------
# 10. DISPLAY EXAMPLES
# --------------------------------------------------

print("\n" + "=" * 60)
print("ENCODING + PADDING EXAMPLES")
print("=" * 60)

for i in range(5):

    print("\nOriginal text:")
    print(train_df.iloc[i]["text"])

    print("\nToken IDs:")
    print(train_sequences[i])

    print("\nPadded sequence:")
    print(train_padded[i])


# --------------------------------------------------
# 11. CHECK FINAL SHAPES
# --------------------------------------------------

print("\n" + "=" * 60)
print("FINAL SEQUENCE SHAPES")
print("=" * 60)

print(
    "Training:",
    len(train_padded),
    "x",
    MAX_LENGTH
)

print(
    "Validation:",
    len(val_padded),
    "x",
    MAX_LENGTH
)

print(
    "Test:",
    len(test_padded),
    "x",
    MAX_LENGTH
)


# --------------------------------------------------
# 12. CHECK UNKNOWN TOKENS
# --------------------------------------------------

def count_unknown_tokens(sequences, unk_id=1):

    total = 0
    unknown = 0

    for sequence in sequences:

        total += len(sequence)

        unknown += sequence.count(unk_id)

    return total, unknown


train_total, train_unknown = count_unknown_tokens(
    train_sequences
)

val_total, val_unknown = count_unknown_tokens(
    val_sequences
)

test_total, test_unknown = count_unknown_tokens(
    test_sequences
)


print("\n" + "=" * 60)
print("UNKNOWN TOKEN ANALYSIS")
print("=" * 60)

print(
    f"Training:   {train_unknown}/{train_total}"
)

print(
    f"Validation: {val_unknown}/{val_total}"
)

print(
    f"Test:       {test_unknown}/{test_total}"
)


# --------------------------------------------------
# 13. SAVE PROCESSED SEQUENCES
# --------------------------------------------------

sequence_data = {
    "train": train_padded,
    "validation": val_padded,
    "test": test_padded
}


print("\n" + "=" * 60)
print("SEQUENCE PREPARATION COMPLETE")
print("=" * 60)

print("All sequences have been encoded and padded.")