from pathlib import Path
import json

import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader

from tokenizer import WordTokenizer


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


# ============================================================
# 2. DATA FILES
# ============================================================

# IMPORTANT:
# Training uses the NEW targeted augmented dataset.
# Validation and test remain completely unchanged.

TRAIN_PATH = (
    DATA_DIR
    / "train_augmented_v2.csv"
)

VAL_PATH = (
    DATA_DIR
    / "validation.csv"
)

TEST_PATH = (
    DATA_DIR
    / "test.csv"
)


# ============================================================
# 3. LOAD DATA
# ============================================================

train_df = pd.read_csv(
    TRAIN_PATH
)

val_df = pd.read_csv(
    VAL_PATH
)

test_df = pd.read_csv(
    TEST_PATH
)


# ============================================================
# 4. CREATE WORD TOKENIZER
# ============================================================

tokenizer = WordTokenizer(
    min_frequency=2
)


# ============================================================
# 5. BUILD VOCABULARY ONLY FROM TRAINING DATA
# ============================================================

tokenizer.fit(
    train_df["text"].tolist()
)


# ============================================================
# 6. SAVE EXACT VOCABULARY USED FOR TRAINING
# ============================================================

VOCAB_PATH = (
    BASE_DIR
    / "models"
    / "vocabulary.json"
)

VOCAB_PATH.parent.mkdir(
    exist_ok=True
)


vocabulary_data = {
    "min_frequency": tokenizer.min_frequency,

    "word_to_id": tokenizer.word_to_id,

    "id_to_word": {
        str(word_id): word
        for word_id, word
        in tokenizer.id_to_word.items()
    }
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
        indent=2
    )


# ============================================================
# 7. CHARACTER TOKENIZER
# ============================================================

CHAR_TOKENIZER_PATH = (
    DATA_DIR
    / "char_tokenizer.json"
)


with open(
    CHAR_TOKENIZER_PATH,
    "r",
    encoding="utf-8"
) as file:

    char_tokenizer_data = json.load(
        file
    )


char_to_id = {
    char: int(char_id)
    for char, char_id
    in char_tokenizer_data[
        "char_to_id"
    ].items()
}


CHAR_PAD_ID = char_to_id.get(
    "<PAD>",
    0
)

CHAR_UNK_ID = char_to_id.get(
    "<UNK>",
    1
)


# ============================================================
# 8. SEQUENCE LENGTHS
# ============================================================

MAX_WORD_LENGTH = 30

MAX_CHAR_LENGTH = 152


# ============================================================
# 9. WORD PADDING
# ============================================================

def pad_word_sequence(
    sequence,
    max_length,
    pad_id
):

    if len(sequence) > max_length:

        sequence = sequence[
            :max_length
        ]

    padding_length = (
        max_length
        - len(sequence)
    )

    sequence = (
        sequence
        + [pad_id] * padding_length
    )

    return sequence


# ============================================================
# 10. CHARACTER ENCODING
# ============================================================

def encode_characters(text):

    text = str(
        text
    ).lower()

    char_ids = []

    for char in text:

        char_ids.append(
            char_to_id.get(
                char,
                CHAR_UNK_ID
            )
        )

    # --------------------------------------------------------
    # Truncate
    # --------------------------------------------------------

    char_ids = char_ids[
        :MAX_CHAR_LENGTH
    ]

    # --------------------------------------------------------
    # Pad
    # --------------------------------------------------------

    char_ids += (
        [CHAR_PAD_ID]
        * (
            MAX_CHAR_LENGTH
            - len(char_ids)
        )
    )

    return char_ids


# ============================================================
# 11. HYBRID SENTIMENT DATASET
# ============================================================

class HybridSentimentDataset(
    Dataset
):

    def __init__(
        self,
        dataframe,
        tokenizer,
        max_word_length,
        max_char_length
    ):

        self.texts = (
            dataframe["text"]
            .astype(str)
            .tolist()
        )

        self.labels = (
            dataframe["label"]
            .astype(int)
            .tolist()
        )

        self.tokenizer = tokenizer

        self.max_word_length = (
            max_word_length
        )

        self.max_char_length = (
            max_char_length
        )


    def __len__(self):

        return len(
            self.texts
        )


    def __getitem__(
        self,
        index
    ):

        text = self.texts[
            index
        ]

        label = self.labels[
            index
        ]


        # ====================================================
        # WORD INPUT
        # ====================================================

        word_ids = (
            self.tokenizer.encode(
                text
            )
        )

        word_ids = pad_word_sequence(
            word_ids,
            self.max_word_length,
            self.tokenizer.pad_id
        )


        # ====================================================
        # CHARACTER INPUT
        # ====================================================

        char_ids = (
            encode_characters(
                text
            )
        )


        # ====================================================
        # CREATE TENSORS
        # ====================================================

        word_input_ids = torch.tensor(
            word_ids,
            dtype=torch.long
        )

        char_input_ids = torch.tensor(
            char_ids,
            dtype=torch.long
        )

        label_tensor = torch.tensor(
            label,
            dtype=torch.long
        )


        return (
            word_input_ids,
            char_input_ids,
            label_tensor
        )


# ============================================================
# 12. CREATE DATASETS
# ============================================================

train_dataset = HybridSentimentDataset(
    train_df,
    tokenizer,
    MAX_WORD_LENGTH,
    MAX_CHAR_LENGTH
)

val_dataset = HybridSentimentDataset(
    val_df,
    tokenizer,
    MAX_WORD_LENGTH,
    MAX_CHAR_LENGTH
)

test_dataset = HybridSentimentDataset(
    test_df,
    tokenizer,
    MAX_WORD_LENGTH,
    MAX_CHAR_LENGTH
)


# ============================================================
# 13. DATALOADER SETTINGS
# ============================================================

BATCH_SIZE = 32


# ============================================================
# 14. CREATE DATALOADERS
# ============================================================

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


# ============================================================
# 15. VOCABULARY SIZES
# ============================================================

WORD_VOCAB_SIZE = len(
    tokenizer
)

CHAR_VOCAB_SIZE = len(
    char_to_id
)


# ============================================================
# 16. DIAGNOSTIC INFORMATION
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print(
        "HYBRID WORD + CHARACTER DATASET"
    )
    print("=" * 60)


    print(
        "\nTraining dataset:"
    )

    print(
        TRAIN_PATH
    )


    print(
        "\nTraining samples:",
        len(train_dataset)
    )

    print(
        "Validation samples:",
        len(val_dataset)
    )

    print(
        "Test samples:",
        len(test_dataset)
    )


    print(
        "\nWord vocabulary size:",
        WORD_VOCAB_SIZE
    )

    print(
        "Character vocabulary size:",
        CHAR_VOCAB_SIZE
    )


    print(
        "\nWord sequence length:",
        MAX_WORD_LENGTH
    )

    print(
        "Character sequence length:",
        MAX_CHAR_LENGTH
    )

    print(
        "Batch size:",
        BATCH_SIZE
    )


    print(
        "\nWord vocabulary saved to:"
    )

    print(
        VOCAB_PATH
    )


    # ========================================================
    # SINGLE SAMPLE
    # ========================================================

    sample = train_dataset[0]

    word_input = sample[0]

    char_input = sample[1]

    label = sample[2]


    print(
        "\n" + "=" * 60
    )

    print(
        "SINGLE SAMPLE"
    )

    print(
        "=" * 60
    )


    print(
        "\nOriginal text:"
    )

    print(
        train_dataset.texts[0]
    )


    print(
        "\nWord input:"
    )

    print(
        word_input
    )


    print(
        "\nWord input shape:"
    )

    print(
        word_input.shape
    )


    print(
        "\nCharacter input:"
    )

    print(
        char_input
    )


    print(
        "\nCharacter input shape:"
    )

    print(
        char_input.shape
    )


    print(
        "\nLabel:"
    )

    print(
        label
    )


    # ========================================================
    # TRAINING BATCH
    # ========================================================

    batch = next(
        iter(train_loader)
    )

    word_batch = batch[0]

    char_batch = batch[1]

    label_batch = batch[2]


    print(
        "\n" + "=" * 60
    )

    print(
        "ONE TRAINING BATCH"
    )

    print(
        "=" * 60
    )


    print(
        "\nWord batch shape:"
    )

    print(
        word_batch.shape
    )


    print(
        "\nCharacter batch shape:"
    )

    print(
        char_batch.shape
    )


    print(
        "\nLabel batch shape:"
    )

    print(
        label_batch.shape
    )


    print(
        "\nEXPECTED SHAPES"
    )

    print(
        "Word input: "
        "(batch_size, 30)"
    )

    print(
        "Character input: "
        "(batch_size, 152)"
    )

    print(
        "Labels: "
        "(batch_size,)"
    )