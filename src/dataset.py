from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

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


# --------------------------------------------------
# 5. MAXIMUM SEQUENCE LENGTH
# --------------------------------------------------

MAX_LENGTH = 30


# --------------------------------------------------
# 6. PADDING FUNCTION
# --------------------------------------------------

def pad_sequence(sequence, max_length, pad_id=0):

    if len(sequence) > max_length:
        sequence = sequence[:max_length]

    padding_length = max_length - len(sequence)

    sequence = sequence + [pad_id] * padding_length

    return sequence


# --------------------------------------------------
# 7. SENTIMENT DATASET CLASS
# --------------------------------------------------

class SentimentDataset(Dataset):

    def __init__(self, dataframe, tokenizer, max_length):

        self.texts = dataframe["text"].tolist()

        self.labels = dataframe["label"].tolist()

        self.tokenizer = tokenizer

        self.max_length = max_length

    def __len__(self):

        return len(self.texts)

    def __getitem__(self, index):

        text = self.texts[index]

        label = self.labels[index]

        # Convert text to token IDs
        sequence = self.tokenizer.encode(text)

        # Pad sequence
        sequence = pad_sequence(
            sequence,
            self.max_length,
            self.tokenizer.pad_id
        )

        # Convert to PyTorch tensors
        input_ids = torch.tensor(
            sequence,
            dtype=torch.long
        )

        label = torch.tensor(
            label,
            dtype=torch.long
        )

        return input_ids, label


# --------------------------------------------------
# 8. CREATE DATASETS
# --------------------------------------------------

train_dataset = SentimentDataset(
    train_df,
    tokenizer,
    MAX_LENGTH
)

val_dataset = SentimentDataset(
    val_df,
    tokenizer,
    MAX_LENGTH
)

test_dataset = SentimentDataset(
    test_df,
    tokenizer,
    MAX_LENGTH
)


# --------------------------------------------------
# 9. CREATE DATALOADERS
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
# 10. TEST DATASET
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("PYTORCH DATASET")
    print("=" * 60)

    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))
    print("Test samples:", len(test_dataset))

    print("\nVocabulary size:", len(tokenizer))

    print("\nBatch size:", BATCH_SIZE)

    # Get one sample
    sample_input, sample_label = train_dataset[0]

    print("\n" + "=" * 60)
    print("SINGLE SAMPLE")
    print("=" * 60)

    print("Input IDs:")
    print(sample_input)

    print("\nInput shape:")
    print(sample_input.shape)

    print("\nLabel:")
    print(sample_label)

    # Get one batch
    batch_inputs, batch_labels = next(
        iter(train_loader)
    )

    print("\n" + "=" * 60)
    print("ONE TRAINING BATCH")
    print("=" * 60)

    print("Input shape:")
    print(batch_inputs.shape)

    print("\nLabel shape:")
    print(batch_labels.shape)

    print("\nFirst input in batch:")
    print(batch_inputs[0])

    print("\nFirst label in batch:")
    print(batch_labels[0])