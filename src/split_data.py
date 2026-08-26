from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split


# Path to processed dataset
DATA_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "processed_dataset.csv"
)


# Load dataset
df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("LOADED PROCESSED DATASET")
print("=" * 60)

print("Total samples:", len(df))


# --------------------------------------------------
# 1. TRAIN / TEMPORARY SPLIT
# --------------------------------------------------

train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    stratify=df["label"]
)


# --------------------------------------------------
# 2. VALIDATION / TEST SPLIT
# --------------------------------------------------

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df["label"]
)


# --------------------------------------------------
# 3. DISPLAY SIZES
# --------------------------------------------------

print("\n" + "=" * 60)
print("DATASET SPLIT")
print("=" * 60)

print(f"Training samples:   {len(train_df)}")
print(f"Validation samples: {len(val_df)}")
print(f"Test samples:       {len(test_df)}")


# --------------------------------------------------
# 4. CHECK CLASS DISTRIBUTION
# --------------------------------------------------

print("\n" + "=" * 60)
print("TRAINING DISTRIBUTION")
print("=" * 60)

print(train_df["label"].value_counts().sort_index())


print("\n" + "=" * 60)
print("VALIDATION DISTRIBUTION")
print("=" * 60)

print(val_df["label"].value_counts().sort_index())


print("\n" + "=" * 60)
print("TEST DISTRIBUTION")
print("=" * 60)

print(test_df["label"].value_counts().sort_index())


# --------------------------------------------------
# 5. SAVE THE SPLITS
# --------------------------------------------------

DATA_DIR = DATA_PATH.parent

train_df.to_csv(DATA_DIR / "train.csv", index=False)
val_df.to_csv(DATA_DIR / "validation.csv", index=False)
test_df.to_csv(DATA_DIR / "test.csv", index=False)


print("\n" + "=" * 60)
print("FILES SAVED")
print("=" * 60)

print("data/train.csv")
print("data/validation.csv")
print("data/test.csv")