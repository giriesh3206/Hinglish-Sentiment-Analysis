from pathlib import Path

import pandas as pd


# ============================================================
# 1. PATHS
# ============================================================

BASE_DIR = (
    Path(__file__)
    .resolve()
    .parent
    .parent
)

DATA_DIR = (
    BASE_DIR
    / "data"
)

TRAIN_PATH = (
    DATA_DIR
    / "train.csv"
)

AUGMENTED_PATH = (
    DATA_DIR
    / "train_augmented.csv"
)


# ============================================================
# 2. LOAD ORIGINAL TRAINING DATA
# ============================================================

df = pd.read_csv(
    TRAIN_PATH
)

print("=" * 70)
print("HINGLISH SENTIMENT DATA AUGMENTATION")
print("=" * 70)

print(
    "\nOriginal training samples:",
    len(df)
)


# ============================================================
# 3. NEW CONTEXTUAL TRAINING EXAMPLES
# ============================================================
#
# Label:
# 0 = Negative
# 1 = Neutral
# 2 = Positive
#
# These examples specifically teach:
#
# - positive sentiment
# - negative sentiment
# - neutral sentiment
# - negation
# - intensifiers
# - Hinglish spelling variations
# - movie/film context
#
# ============================================================

new_examples = [

    # --------------------------------------------------------
    # POSITIVE
    # --------------------------------------------------------

    ("movie achhi hai", 2),
    ("movie bahut achhi hai", 2),
    ("movie acchi hai", 2),
    ("movie bahut acchi hai", 2),
    ("movie achha hai", 2),
    ("movie bahut acha hai", 2),
    ("movie accha hai", 2),
    ("movie ekdum achhi hai", 2),

    ("film achhi hai", 2),
    ("film bahut achhi hai", 2),
    ("film acchi hai", 2),
    ("film bahut acchi hai", 2),
    ("film achha hai", 2),
    ("film bahut acha hai", 2),

    ("mujhe movie pasand hai", 2),
    ("mujhe movie bahut pasand hai", 2),
    ("mujhe film pasand hai", 2),
    ("mujhe film bahut pasand hai", 2),
    ("movie mujhe pasand aayi", 2),
    ("film mujhe pasand aayi", 2),
    ("movie bahut pasand aayi", 2),
    ("film bahut pasand aayi", 2),

    ("movie mast hai", 2),
    ("movie ekdum mast hai", 2),
    ("film mast hai", 2),
    ("film ekdum mast hai", 2),

    ("movie bahut badhiya hai", 2),
    ("film bahut badhiya hai", 2),
    ("movie zabardast hai", 2),
    ("film zabardast hai", 2),
    ("movie kamaal ki hai", 2),
    ("film kamaal ki hai", 2),
    ("movie super hai", 2),
    ("film super hai", 2),

    ("yeh movie bahut acchi hai", 2),
    ("ye movie bahut achhi hai", 2),
    ("yeh film bahut acchi hai", 2),
    ("ye film bahut achhi hai", 2),

    ("movie dekh ke maza aa gaya", 2),
    ("film dekh ke maza aa gaya", 2),
    ("movie dekhkar bahut accha laga", 2),
    ("film dekhkar bahut accha laga", 2),
    ("mujhe movie bahut acchi lagi", 2),
    ("mujhe film bahut acchi lagi", 2),

    # --------------------------------------------------------
    # POSITIVE SPELLING VARIATIONS
    # --------------------------------------------------------

    ("movie bohot achhi hai", 2),
    ("movie bohot acchi hai", 2),
    ("film bohot achi hai", 2),
    ("film bohot achha hai", 2),
    ("movie ekdum acchi hai", 2),
    ("movie ekdam achhi hai", 2),
    ("film ekdum mast hai", 2),
    ("film ekdam mast hai", 2),


    # --------------------------------------------------------
    # NEGATIVE
    # --------------------------------------------------------

    ("movie kharab hai", 0),
    ("movie bahut kharab hai", 0),
    ("film kharab hai", 0),
    ("film bahut kharab hai", 0),

    ("movie bakwas hai", 0),
    ("film bakwas hai", 0),
    ("movie bilkul bakwas hai", 0),
    ("film bilkul bakwas hai", 0),

    ("movie bekaar hai", 0),
    ("film bekaar hai", 0),
    ("movie bahut bekaar hai", 0),
    ("film bahut bekaar hai", 0),

    ("movie bekar hai", 0),
    ("film bekar hai", 0),

    ("movie buri hai", 0),
    ("film buri hai", 0),
    ("movie bahut buri hai", 0),
    ("film bahut buri hai", 0),

    ("movie ghatiya hai", 0),
    ("film ghatiya hai", 0),
    ("movie bahut ghatiya hai", 0),
    ("film bahut ghatiya hai", 0),

    ("movie bakwaas hai", 0),
    ("film bakwaas hai", 0),

    ("yeh movie bakwas hai", 0),
    ("ye movie bakwas hai", 0),
    ("yeh film bakwas hai", 0),
    ("ye film bakwas hai", 0),

    ("movie dekhna bekaar hai", 0),
    ("film dekhna bekaar hai", 0),
    ("movie dekh ke bura laga", 0),
    ("film dekh ke bura laga", 0),

    ("mujhe movie bilkul pasand nahi aayi", 0),
    ("mujhe film bilkul pasand nahi aayi", 0),
    ("mujhe movie pasand nahi aayi", 0),
    ("mujhe film pasand nahi aayi", 0),

    ("mujhe movie pasand nahi hai", 0),
    ("mujhe film pasand nahi hai", 0),

    ("movie mujhe pasand nahi aayi", 0),
    ("film mujhe pasand nahi aayi", 0),

    ("movie achhi nahi hai", 0),
    ("movie acchi nahi hai", 0),
    ("movie achha nahi hai", 0),
    ("movie acha nahi hai", 0),

    ("film achhi nahi hai", 0),
    ("film acchi nahi hai", 0),
    ("film achha nahi hai", 0),
    ("film acha nahi hai", 0),

    ("yeh movie achhi nahi hai", 0),
    ("yeh movie acchi nahi hai", 0),
    ("yeh film achhi nahi hai", 0),
    ("yeh film acchi nahi hai", 0),

    ("movie bilkul achhi nahi hai", 0),
    ("film bilkul achhi nahi hai", 0),

    ("movie bahut kharab hai yaar", 0),
    ("film bahut kharab hai yaar", 0),
    ("movie ekdum bakwas hai", 0),
    ("film ekdum bakwas hai", 0),


    # --------------------------------------------------------
    # NEGATIVE SPELLING VARIATIONS
    # --------------------------------------------------------

    ("movie khraab hai", 0),
    ("film khraab hai", 0),
    ("movie bekar hai", 0),
    ("film bekar hai", 0),
    ("movie bakwaas hai", 0),
    ("film bakwaas hai", 0),
    ("movie bahut bekar hai", 0),
    ("film bahut bekar hai", 0),


    # --------------------------------------------------------
    # NEUTRAL
    # --------------------------------------------------------

    ("movie okay hai", 1),
    ("film okay hai", 1),
    ("movie ok hai", 1),
    ("film ok hai", 1),

    ("movie theek hai", 1),
    ("film theek hai", 1),
    ("movie thik hai", 1),
    ("film thik hai", 1),

    ("movie normal hai", 1),
    ("film normal hai", 1),

    ("movie average hai", 1),
    ("film average hai", 1),

    ("movie theek thaak hai", 1),
    ("film theek thaak hai", 1),

    ("movie kuch khaas nahi hai", 1),
    ("film kuch khaas nahi hai", 1),

    ("movie bas theek hai", 1),
    ("film bas theek hai", 1),

    ("movie ordinary hai", 1),
    ("film ordinary hai", 1),

    ("movie dekhne layak hai", 1),
    ("film dekhne layak hai", 1),
]


# ============================================================
# 4. CREATE DATAFRAME
# ============================================================

augmented_df = pd.DataFrame(
    new_examples,
    columns=[
        "text",
        "label"
    ]
)


# ============================================================
# 5. ADD UNIQUE IDs
# ============================================================

start_id = (
    int(
        df["id"].max()
    )
    + 1
)

augmented_df.insert(
    0,
    "id",
    range(
        start_id,
        start_id
        + len(augmented_df)
    )
)


# ============================================================
# 6. REMOVE DUPLICATES
# ============================================================

augmented_df = (
    augmented_df
    .drop_duplicates(
        subset=["text"]
    )
)


# ============================================================
# 7. COMBINE ORIGINAL + AUGMENTED
# ============================================================

combined_df = pd.concat(
    [
        df,
        augmented_df
    ],
    ignore_index=True
)


# ============================================================
# 8. SHUFFLE
# ============================================================

combined_df = combined_df.sample(
    frac=1,
    random_state=42
).reset_index(
    drop=True
)


# ============================================================
# 9. SAVE
# ============================================================

combined_df.to_csv(
    AUGMENTED_PATH,
    index=False
)


# ============================================================
# 10. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 70)

print(
    "AUGMENTATION COMPLETE"
)

print("=" * 70)

print(
    "\nOriginal samples:",
    len(df)
)

print(
    "New samples:",
    len(augmented_df)
)

print(
    "Final samples:",
    len(combined_df)
)


# ============================================================
# 11. LABEL DISTRIBUTION
# ============================================================

print(
    "\nFinal label distribution:"
)

label_counts = (
    combined_df["label"]
    .value_counts()
    .sort_index()
)


label_names = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}


for label in [0, 1, 2]:

    count = label_counts.get(
        label,
        0
    )

    print(
        f"{label} "
        f"({label_names[label]}): "
        f"{count}"
    )


# ============================================================
# 12. OUTPUT PATH
# ============================================================

print(
    "\nSaved augmented dataset:"
)

print(
    AUGMENTED_PATH
)

print(
    "\nIMPORTANT:"
)

print(
    "The original train.csv was NOT modified."
)

print(
    "Validation and test datasets were NOT modified."
)