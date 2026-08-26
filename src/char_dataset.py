from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"


# --------------------------------------------------
# 2. LOAD CHARACTER DATA
# --------------------------------------------------

train_data = torch.load(
    DATA_DIR / "char_train.pt",
    weights_only=False
)

val_data = torch.load(
    DATA_DIR / "char_validation.pt",
    weights_only=False
)

test_data = torch.load(
    DATA_DIR / "char_test.pt",
    weights_only=False
)


# --------------------------------------------------
# 3. CHARACTER DATASET
# --------------------------------------------------

class CharacterSentimentDataset(Dataset):

    def __init__(self, data):

        self.sequences = torch.tensor(
            data["sequences"],
            dtype=torch.long
        )

        self.labels = torch.tensor(
            data["labels"],
            dtype=torch.long
        )


    def __len__(self):

        return len(self.labels)


    def __getitem__(self, index):

        return (
            self.sequences[index],
            self.labels[index]
        )


# --------------------------------------------------
# 4. CREATE DATASETS
# --------------------------------------------------

train_dataset = CharacterSentimentDataset(
    train_data
)

val_dataset = CharacterSentimentDataset(
    val_data
)

test_dataset = CharacterSentimentDataset(
    test_data
)


# --------------------------------------------------
# 5. DATA LOADERS
# --------------------------------------------------

BATCH_SIZE = 32


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# --------------------------------------------------
# 6. VOCABULARY INFORMATION
# --------------------------------------------------

import json


with open(
    DATA_DIR / "char_tokenizer.json",
    "r",
    encoding="utf-8"
) as file:

    tokenizer_data = json.load(file)


VOCAB_SIZE = len(
    tokenizer_data["char_to_id"]
)

MAX_LENGTH = tokenizer_data["max_length"]


# --------------------------------------------------
# 7. INFORMATION
# --------------------------------------------------

print("=" * 60)
print("CHARACTER PYTORCH DATASET")
print("=" * 60)

print(
    f"Training samples:   {len(train_dataset)}"
)

print(
    f"Validation samples: {len(val_dataset)}"
)

print(
    f"Test samples:       {len(test_dataset)}"
)

print(
    f"Vocabulary size:    {VOCAB_SIZE}"
)

print(
    f"Sequence length:    {MAX_LENGTH}"
)

print(
    f"Batch size:         {BATCH_SIZE}"
)


# --------------------------------------------------
# 8. SINGLE SAMPLE
# --------------------------------------------------

print("\n" + "=" * 60)
print("SINGLE SAMPLE")
print("=" * 60)

sample_input, sample_label = train_dataset[0]

print("\nInput IDs:")
print(sample_input)

print("\nInput shape:")
print(sample_input.shape)

print("\nLabel:")
print(sample_label)


# --------------------------------------------------
# 9. ONE TRAINING BATCH
# --------------------------------------------------

print("\n" + "=" * 60)
print("ONE TRAINING BATCH")
print("=" * 60)

batch_inputs, batch_labels = next(
    iter(train_loader)
)

print("\nInput shape:")
print(batch_inputs.shape)

print("\nLabel shape:")
print(batch_labels.shape)

print("\nFirst input in batch:")
print(batch_inputs[0])

print("\nFirst label in batch:")
print(batch_labels[0])