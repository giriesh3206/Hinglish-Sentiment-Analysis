from pathlib import Path
import pandas as pd

from tokenizer import WordTokenizer


# ============================================================
# 1. PATH
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = BASE_DIR / "data" / "train.csv"


# ============================================================
# 2. LOAD DATA
# ============================================================

df = pd.read_csv(TRAIN_PATH)


print("=" * 70)
print("HINGLISH SENTIMENT DATA DIAGNOSTIC")
print("=" * 70)

print("\nDataset path:")
print(TRAIN_PATH)

print("\nColumns:")
print(df.columns.tolist())

print("\nNumber of training samples:")
print(len(df))


# ============================================================
# 3. CHECK LABEL DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("LABEL DISTRIBUTION")
print("=" * 70)

print(
    df["label"]
    .value_counts()
    .sort_index()
)


# ============================================================
# 4. SHOW EXAMPLES FOR EACH LABEL
# ============================================================

print("\n" + "=" * 70)
print("EXAMPLES BY LABEL")
print("=" * 70)

for label in sorted(df["label"].unique()):

    print(f"\nLABEL {label}")
    print("-" * 50)

    examples = (
        df[df["label"] == label]["text"]
        .head(15)
        .tolist()
    )

    for text in examples:
        print(text)


# ============================================================
# 5. CREATE TOKENIZER
# ============================================================

tokenizer = WordTokenizer(
    min_frequency=2
)

tokenizer.fit(
    df["text"].tolist()
)


print("\n" + "=" * 70)
print("TOKENIZER")
print("=" * 70)

print("Vocabulary size:")
print(len(tokenizer))


# ============================================================
# 6. TEST SENTENCES
# ============================================================

test_sentences = [

    "yeh movie bakwas hai",

    "mujhe movie bilkul pasand nahi aayi",

    "bahut kharab film hai",

    "movie okay hai",

    "yeh movie bahut acchi hai",

    "movie ekdum mast hai",

    "bekaar movie hai",

    "bahut achhi film hai"

]


print("\n" + "=" * 70)
print("TOKENIZATION TEST")
print("=" * 70)


for text in test_sentences:

    token_ids = tokenizer.encode(text)

    print("\nText:")
    print(text)

    print("Token IDs:")
    print(token_ids)


# ============================================================
# 7. CHECK IMPORTANT WORDS
# ============================================================

important_words = [

    "bakwas",
    "kharab",
    "bekaar",
    "pasand",
    "nahi",
    "acchi",
    "achhi",
    "mast",
    "okay",
    "movie",
    "film",
    "bahut"

]


print("\n" + "=" * 70)
print("IMPORTANT WORD VOCABULARY CHECK")
print("=" * 70)


for word in important_words:

    if word in tokenizer.word_to_id:

        word_id = tokenizer.word_to_id[word]

        print(
            f"{word:12} -> ID {word_id}"
        )

    else:

        print(
            f"{word:12} -> NOT IN VOCABULARY"
        )


# ============================================================
# 8. CHECK WORD FREQUENCY IN TRAINING DATA
# ============================================================

print("\n" + "=" * 70)
print("IMPORTANT WORDS IN TRAINING DATA")
print("=" * 70)


for word in important_words:

    matches = df[
        df["text"]
        .astype(str)
        .str.lower()
        .str.contains(
            rf"\b{word}\b",
            regex=True,
            na=False
        )
    ]

    print(
        f"\n{word}: {len(matches)} occurrences"
    )

    if len(matches) > 0:

        print(
            matches[
                ["text", "label"]
            ]
            .head(5)
            .to_string(index=False)
        )


# ============================================================
# 9. LABEL DISTRIBUTION FOR IMPORTANT WORDS
# ============================================================

print("\n" + "=" * 70)
print("SENTIMENT DISTRIBUTION OF IMPORTANT WORDS")
print("=" * 70)


for word in important_words:

    matches = df[
        df["text"]
        .astype(str)
        .str.lower()
        .str.contains(
            rf"\b{word}\b",
            regex=True,
            na=False
        )
    ]

    if len(matches) > 0:

        distribution = (
            matches["label"]
            .value_counts()
            .sort_index()
            .to_dict()
        )

        print(
            f"{word:12} -> {distribution}"
        )

    else:

        print(
            f"{word:12} -> NO MATCHES"
        )


# ============================================================
# 10. DIRECT TOKEN ID CHECK
# ============================================================

print("\n" + "=" * 70)
print("DIRECT TOKEN ID CHECK")
print("=" * 70)

for word in important_words:

    word_id = tokenizer.word_to_id.get(word)

    if word_id is not None:

        print(
            f"{word:12} -> {word_id}"
        )

    else:

        print(
            f"{word:12} -> <UNK>"
        )


# ============================================================
# 11. DIAGNOSTIC COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("DIAGNOSTIC COMPLETE")
print("=" * 70)

print("\nImportant things to check above:")

print("1. Label 0 should represent Negative.")
print("2. Label 1 should represent Neutral.")
print("3. Label 2 should represent Positive.")
print("4. Important sentiment words should appear in vocabulary.")
print("5. Important words should occur in the training data.")

print("\nDo NOT retrain the models yet.")