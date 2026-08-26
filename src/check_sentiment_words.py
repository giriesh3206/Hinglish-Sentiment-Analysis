from pathlib import Path

import pandas as pd


# ============================================================
# 1. PATH
# ============================================================

BASE_DIR = (
    Path(__file__)
    .resolve()
    .parent
    .parent
)

DATA_PATH = (
    BASE_DIR
    / "data"
    / "train.csv"
)


# ============================================================
# 2. LOAD TRAINING DATA
# ============================================================

df = pd.read_csv(
    DATA_PATH
)


# ============================================================
# 3. WORDS WE WANT TO INVESTIGATE
# ============================================================

WORDS = [

    # Positive words
    "acha",
    "accha",
    "achha",
    "achi",
    "acchi",
    "achhi",
    "pasand",
    "mast",

    # Negative words
    "kharab",
    "karab",
    "bakwas",
    "bekaar",
    "bekar",
    "bura",
    "buri",

    # Negation
    "nahi"
]


# ============================================================
# 4. LABEL NAMES
# ============================================================

LABEL_NAMES = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}


# ============================================================
# 5. HEADER
# ============================================================

print("=" * 70)

print(
    "HINGLISH SENTIMENT WORD DIAGNOSTIC"
)

print("=" * 70)

print(
    "\nDataset:"
)

print(
    DATA_PATH
)

print(
    "\nTotal training samples:",
    len(df)
)


# ============================================================
# 6. BASIC LABEL DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)

print(
    "OVERALL LABEL DISTRIBUTION"
)

print("=" * 70)

label_counts = (
    df["label"]
    .value_counts()
    .sort_index()
)

for label, count in label_counts.items():

    print(
        f"{label} "
        f"({LABEL_NAMES.get(label, 'Unknown')}): "
        f"{count}"
    )


# ============================================================
# 7. SEARCH EACH SENTIMENT WORD
# ============================================================

for word in WORDS:

    print("\n" + "=" * 70)

    print(
        f"WORD: {word}"
    )

    print("=" * 70)


    # --------------------------------------------------------
    # Search exact word
    # --------------------------------------------------------

    mask = (
        df["text"]
        .astype(str)
        .str.lower()
        .str.contains(
            rf"\b{word}\b",
            regex=True,
            na=False
        )
    )


    matches = df[
        mask
    ]


    # --------------------------------------------------------
    # Number of occurrences
    # --------------------------------------------------------

    print(
        "Occurrences:",
        len(matches)
    )


    if len(matches) == 0:

        print(
            "No examples found."
        )

        continue


    # --------------------------------------------------------
    # Label distribution
    # --------------------------------------------------------

    print(
        "\nLabel distribution:"
    )


    counts = (
        matches["label"]
        .value_counts()
        .sort_index()
    )


    for label in [0, 1, 2]:

        count = counts.get(
            label,
            0
        )

        print(
            f"{label} "
            f"({LABEL_NAMES[label]}): "
            f"{count}"
        )


    # --------------------------------------------------------
    # Percentages
    # --------------------------------------------------------

    print(
        "\nLabel percentages:"
    )


    total = len(matches)


    for label in [0, 1, 2]:

        count = counts.get(
            label,
            0
        )

        percentage = (
            count / total * 100
        )


        print(
            f"{LABEL_NAMES[label]}: "
            f"{percentage:.2f}%"
        )


    # --------------------------------------------------------
    # Show examples from each label
    # --------------------------------------------------------

    print(
        "\nExamples by label:"
    )


    for label in [0, 1, 2]:

        label_matches = matches[
            matches["label"] == label
        ]


        print(
            f"\n--- {LABEL_NAMES[label]} ---"
        )


        if len(label_matches) == 0:

            print(
                "No examples."
            )

            continue


        for _, row in (
            label_matches
            .head(5)
            .iterrows()
        ):

            print(
                f"- {row['text']}"
            )


# ============================================================
# 8. CONTEXTUAL NEGATION CHECK
# ============================================================

print("\n" + "=" * 70)

print(
    "NEGATION + SENTIMENT CHECK"
)

print("=" * 70)


NEGATION_PHRASES = [

    "pasand nahi",
    "acha nahi",
    "accha nahi",
    "achha nahi",
    "achi nahi",
    "acchi nahi",
    "achhi nahi",
    "mast nahi",
    "kharab nahi",
    "bakwas nahi",
    "bekaar nahi"
]


for phrase in NEGATION_PHRASES:

    mask = (
        df["text"]
        .astype(str)
        .str.lower()
        .str.contains(
            phrase,
            regex=False,
            na=False
        )
    )


    matches = df[
        mask
    ]


    print("\n" + "-" * 60)

    print(
        f"PHRASE: {phrase}"
    )

    print(
        "Occurrences:",
        len(matches)
    )


    if len(matches) == 0:

        print(
            "No examples found."
        )

        continue


    counts = (
        matches["label"]
        .value_counts()
        .sort_index()
    )


    print(
        "Labels:"
    )


    for label in [0, 1, 2]:

        count = counts.get(
            label,
            0
        )

        print(
            f"{LABEL_NAMES[label]}: "
            f"{count}"
        )


    print(
        "\nExamples:"
    )


    for _, row in (
        matches
        .head(5)
        .iterrows()
    ):

        label = int(
            row["label"]
        )


        print(
            f"[{LABEL_NAMES[label]}] "
            f"{row['text']}"
        )


# ============================================================
# 9. COMPLETE
# ============================================================

print("\n" + "=" * 70)

print(
    "DIAGNOSTIC COMPLETE"
)

print("=" * 70)