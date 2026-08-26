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
    / "train_augmented_v2.csv"
)


# ============================================================
# 2. LOAD ORIGINAL TRAINING DATA
# ============================================================

train_df = pd.read_csv(
    TRAIN_PATH
)


print("=" * 70)
print("TARGETED HINGLISH SENTIMENT AUGMENTATION")
print("=" * 70)

print(
    "\nOriginal training samples:",
    len(train_df)
)


# ============================================================
# 3. TARGETED EXAMPLES
# ============================================================
#
# Labels:
#
# 0 = Negative
# 1 = Neutral
# 2 = Positive
#
# These examples specifically teach:
#
# - Positive sentiment words
# - Negative sentiment words
# - Phrase-level sentiment
# - Negation
# - Hinglish spelling variations
# - Movie/film context
#
# ============================================================

targeted_examples = [

    # --------------------------------------------------------
    # POSITIVE: ACHHA / ACHA / ACCHA
    # --------------------------------------------------------

    ("movie achha hai", 2),
    ("film achha hai", 2),
    ("movie acha hai", 2),
    ("film acha hai", 2),
    ("movie accha hai", 2),
    ("film accha hai", 2),

    ("bahut acha movie hai", 2),
    ("bahut achha movie hai", 2),
    ("bahut accha movie hai", 2),

    ("bahut acha film hai", 2),
    ("bahut achha film hai", 2),
    ("bahut accha film hai", 2),

    ("ye movie acha hai", 2),
    ("ye movie achha hai", 2),
    ("ye movie accha hai", 2),

    ("ye film acha hai", 2),
    ("ye film achha hai", 2),
    ("ye film accha hai", 2),


    # --------------------------------------------------------
    # POSITIVE: ACHHI / ACCHI
    # --------------------------------------------------------

    ("movie achhi hai", 2),
    ("movie acchi hai", 2),

    ("film achhi hai", 2),
    ("film acchi hai", 2),

    ("bahut achhi movie hai", 2),
    ("bahut acchi movie hai", 2),

    ("bahut achhi film hai", 2),
    ("bahut acchi film hai", 2),

    ("ye movie bahut achhi hai", 2),
    ("ye movie bahut acchi hai", 2),

    ("ye film bahut achhi hai", 2),
    ("ye film bahut acchi hai", 2),

    ("movie bohot achhi hai", 2),
    ("movie bohot acchi hai", 2),

    ("film bohot achhi hai", 2),
    ("film bohot acchi hai", 2),

    ("movie ekdum achhi hai", 2),
    ("movie ekdum acchi hai", 2),

    ("film ekdum achhi hai", 2),
    ("film ekdum acchi hai", 2),


    # --------------------------------------------------------
    # POSITIVE: PASAND
    # --------------------------------------------------------

    ("mujhe movie pasand hai", 2),
    ("mujhe film pasand hai", 2),

    ("movie mujhe pasand hai", 2),
    ("film mujhe pasand hai", 2),

    ("mujhe ye movie pasand hai", 2),
    ("mujhe ye film pasand hai", 2),

    ("movie bahut pasand hai", 2),
    ("film bahut pasand hai", 2),

    ("mujhe movie bahut pasand hai", 2),
    ("mujhe film bahut pasand hai", 2),


    # --------------------------------------------------------
    # POSITIVE: MAST
    # --------------------------------------------------------

    ("movie mast hai", 2),
    ("film mast hai", 2),

    ("movie ekdum mast hai", 2),
    ("film ekdum mast hai", 2),

    ("movie bahut mast hai", 2),
    ("film bahut mast hai", 2),

    ("ye movie mast hai", 2),
    ("ye film mast hai", 2),


    # --------------------------------------------------------
    # POSITIVE: GOOD / BADIYA
    # --------------------------------------------------------

    ("movie bahut badiya hai", 2),
    ("film bahut badiya hai", 2),

    ("movie ekdum badiya hai", 2),
    ("film ekdum badiya hai", 2),

    ("movie zabardast hai", 2),
    ("film zabardast hai", 2),

    ("movie kamaal hai", 2),
    ("film kamaal hai", 2),


    # ========================================================
    # NEGATIVE: KHARAB
    # ========================================================

    ("movie kharab hai", 0),
    ("film kharab hai", 0),

    ("bahut kharab movie hai", 0),
    ("bahut kharab film hai", 0),

    ("ye movie kharab hai", 0),
    ("ye film kharab hai", 0),

    ("movie bahut kharab hai", 0),
    ("film bahut kharab hai", 0),


    # ========================================================
    # NEGATIVE: BEKAAR
    # ========================================================

    ("movie bekaar hai", 0),
    ("film bekaar hai", 0),

    ("bahut bekaar movie hai", 0),
    ("bahut bekaar film hai", 0),

    ("ye movie bekaar hai", 0),
    ("ye film bekaar hai", 0),

    ("movie ekdum bekaar hai", 0),
    ("film ekdum bekaar hai", 0),


    # ========================================================
    # NEGATIVE: BAKWAS
    # ========================================================

    ("movie bakwas hai", 0),
    ("film bakwas hai", 0),

    ("bahut bakwas movie hai", 0),
    ("bahut bakwas film hai", 0),

    ("ye movie bakwas hai", 0),
    ("ye film bakwas hai", 0),

    ("movie ekdum bakwas hai", 0),
    ("film ekdum bakwas hai", 0),


    # ========================================================
    # NEGATIVE: PASAND NAHI
    # ========================================================

    ("mujhe movie pasand nahi hai", 0),
    ("mujhe film pasand nahi hai", 0),

    ("movie mujhe pasand nahi hai", 0),
    ("film mujhe pasand nahi hai", 0),

    ("mujhe ye movie pasand nahi hai", 0),
    ("mujhe ye film pasand nahi hai", 0),

    ("mujhe movie bilkul pasand nahi hai", 0),
    ("mujhe film bilkul pasand nahi hai", 0),

    ("mujhe movie pasand nahi aayi", 0),
    ("mujhe film pasand nahi aayi", 0),

    ("movie mujhe bilkul pasand nahi aayi", 0),
    ("film mujhe bilkul pasand nahi aayi", 0),


    # ========================================================
    # NEGATIVE: ACHHA NAHI
    # ========================================================

    ("movie acha nahi hai", 0),
    ("movie achha nahi hai", 0),
    ("movie accha nahi hai", 0),

    ("film acha nahi hai", 0),
    ("film achha nahi hai", 0),
    ("film accha nahi hai", 0),

    ("movie achhi nahi hai", 0),
    ("movie acchi nahi hai", 0),

    ("film achhi nahi hai", 0),
    ("film acchi nahi hai", 0),

    ("movie bahut achhi nahi hai", 0),
    ("movie bahut acchi nahi hai", 0),

    ("film bahut achhi nahi hai", 0),
    ("film bahut acchi nahi hai", 0),


    # ========================================================
    # NEGATIVE: KHARAB / BEKAAR WITH CONTEXT
    # ========================================================

    ("mujhe movie kharab lagi", 0),
    ("mujhe film kharab lagi", 0),

    ("mujhe movie bekaar lagi", 0),
    ("mujhe film bekaar lagi", 0),

    ("mujhe movie bakwas lagi", 0),
    ("mujhe film bakwas lagi", 0),

    ("ye movie dekhna bekaar hai", 0),
    ("ye film dekhna bekaar hai", 0),

    ("ye movie dekhna bakwas hai", 0),
    ("ye film dekhna bakwas hai", 0),


    # ========================================================
    # NEUTRAL: OKAY / THEEK
    # ========================================================

    ("movie okay hai", 1),
    ("film okay hai", 1),

    ("movie ok hai", 1),
    ("film ok hai", 1),

    ("movie theek hai", 1),
    ("film theek hai", 1),

    ("movie thik hai", 1),
    ("film thik hai", 1),

    ("movie average hai", 1),
    ("film average hai", 1),

    ("movie normal hai", 1),
    ("film normal hai", 1),

    ("movie theek thaak hai", 1),
    ("film theek thaak hai", 1),
]


# ============================================================
# 4. CREATE AUGMENTATION DATAFRAME
# ============================================================

augmentation_df = pd.DataFrame(
    targeted_examples,
    columns=[
        "text",
        "label"
    ]
)


# ============================================================
# 5. REMOVE DUPLICATES
# ============================================================

augmentation_df = (
    augmentation_df
    .drop_duplicates(
        subset=[
            "text",
            "label"
        ]
    )
    .reset_index(
        drop=True
    )
)


# ============================================================
# 6. SHOW AUGMENTATION DISTRIBUTION
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "TARGETED AUGMENTATION DISTRIBUTION"
)

print(
    "=" * 70
)

print(
    augmentation_df[
        "label"
    ].value_counts()
    .sort_index()
)


print(
    "\nLabel meaning:"
)

print(
    "0 = Negative"
)

print(
    "1 = Neutral"
)

print(
    "2 = Positive"
)


# ============================================================
# 7. COMBINE WITH ORIGINAL TRAINING DATA
# ============================================================

combined_df = pd.concat(
    [
        train_df,
        augmentation_df
    ],
    ignore_index=True
)


# ============================================================
# 8. REMOVE EXACT DUPLICATES
# ============================================================

combined_df = (
    combined_df
    .drop_duplicates(
        subset=[
            "text",
            "label"
        ]
    )
    .reset_index(
        drop=True
    )
)


# ============================================================
# 9. SAVE
# ============================================================

combined_df.to_csv(
    AUGMENTED_PATH,
    index=False,
    encoding="utf-8"
)


# ============================================================
# 10. FINAL INFORMATION
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "TARGETED AUGMENTATION COMPLETE"
)

print(
    "=" * 70
)


print(
    "\nOriginal training samples:",
    len(train_df)
)


print(
    "Targeted examples added:",
    len(augmentation_df)
)


print(
    "Final training samples:",
    len(combined_df)
)


print(
    "\nFinal label distribution:"
)

print(
    combined_df[
        "label"
    ].value_counts()
    .sort_index()
)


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
    "Original train.csv was NOT modified."
)

print(
    "validation.csv was NOT modified."
)

print(
    "test.csv was NOT modified."
)