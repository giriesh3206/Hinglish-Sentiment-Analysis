from pathlib import Path
import json

import torch

from tokenizer import WordTokenizer
from hybrid_gru_model import HybridGRUSentimentClassifier


# ============================================================
# 1. DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ============================================================
# 2. BASE DIRECTORY
# ============================================================

BASE_DIR = (
    Path(__file__)
    .resolve()
    .parent
    .parent
)


# ============================================================
# 3. FILE PATHS
# ============================================================

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "hybrid_gru_model.pth"
)

WORD_VOCAB_PATH = (
    BASE_DIR
    / "models"
    / "vocabulary.json"
)

CHAR_VOCAB_PATH = (
    BASE_DIR
    / "data"
    / "char_tokenizer.json"
)


# ============================================================
# 4. LOAD WORD VOCABULARY
# ============================================================

with open(
    WORD_VOCAB_PATH,
    "r",
    encoding="utf-8"
) as file:

    vocabulary_data = json.load(file)


# ============================================================
# 5. CREATE WORD TOKENIZER
# ============================================================

tokenizer = WordTokenizer(
    min_frequency=vocabulary_data[
        "min_frequency"
    ]
)


# ============================================================
# 6. RESTORE WORD-TO-ID
# ============================================================

tokenizer.word_to_id = {
    word: int(word_id)
    for word, word_id
    in vocabulary_data[
        "word_to_id"
    ].items()
}


# ============================================================
# 7. RESTORE ID-TO-WORD
# ============================================================

raw_id_to_word = vocabulary_data[
    "id_to_word"
]

tokenizer.id_to_word = {}

for key, value in raw_id_to_word.items():

    try:

        # Example:
        # {"0": "<PAD>"}

        tokenizer.id_to_word[
            int(key)
        ] = value

    except ValueError:

        # Example:
        # {"<PAD>": "0"}

        tokenizer.id_to_word[
            int(value)
        ] = key


# ============================================================
# 8. DISPLAY WORD VOCABULARY
# ============================================================

print("\nWord vocabulary loaded.")

print(
    "Word vocabulary size:",
    len(tokenizer)
)

print(
    "Word PAD ID:",
    tokenizer.pad_id
)


# ============================================================
# 9. LOAD CHARACTER VOCABULARY
# ============================================================

with open(
    CHAR_VOCAB_PATH,
    "r",
    encoding="utf-8"
) as file:

    char_vocabulary_data = json.load(file)


# ============================================================
# 10. RESTORE CHARACTER VOCABULARY
# ============================================================

char_to_id = {
    char: int(char_id)
    for char, char_id
    in char_vocabulary_data[
        "char_to_id"
    ].items()
}


# ============================================================
# 11. CHARACTER SPECIAL TOKENS
# ============================================================

CHAR_PAD_ID = char_to_id.get(
    "<PAD>",
    0
)

CHAR_UNK_ID = char_to_id.get(
    "<UNK>",
    1
)


CHAR_VOCAB_SIZE = len(
    char_to_id
)


print(
    "Character vocabulary size:",
    CHAR_VOCAB_SIZE
)


# ============================================================
# 12. MODEL CONFIGURATION
# ============================================================

WORD_EMBEDDING_DIM = 128

CHAR_EMBEDDING_DIM = 64

WORD_HIDDEN_DIM = 128

CHAR_HIDDEN_DIM = 128

# IMPORTANT:
# The saved Hybrid GRU model was trained
# with ONE GRU layer.

NUM_LAYERS = 1

NUM_CLASSES = 3

DROPOUT = 0.3


# ============================================================
# 13. CREATE HYBRID GRU MODEL
# ============================================================

model = HybridGRUSentimentClassifier(

    word_vocab_size=len(tokenizer),

    char_vocab_size=CHAR_VOCAB_SIZE,

    word_embedding_dim=WORD_EMBEDDING_DIM,

    char_embedding_dim=CHAR_EMBEDDING_DIM,

    word_hidden_dim=WORD_HIDDEN_DIM,

    char_hidden_dim=CHAR_HIDDEN_DIM,

    num_layers=NUM_LAYERS,

    num_classes=NUM_CLASSES,

    dropout=DROPOUT
)


model = model.to(device)


# ============================================================
# 14. LOAD TRAINED MODEL
# ============================================================

state_dict = torch.load(
    MODEL_PATH,
    map_location=device
)

model.load_state_dict(
    state_dict
)

model.eval()


print("\nHybrid GRU model loaded successfully.")

print(
    "Model path:"
)

print(
    MODEL_PATH
)


# ============================================================
# 15. DISPLAY MODEL ARCHITECTURE
# ============================================================

print("\nModel architecture:")

print(model)


# ============================================================
# 16. SENTIMENT LABELS
# ============================================================

LABELS = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}


# ============================================================
# 17. SEQUENCE LENGTHS
# ============================================================

MAX_WORD_LENGTH = 30

MAX_CHAR_LENGTH = 152


# ============================================================
# 18. WORD ENCODING
# ============================================================

def encode_words(text):

    word_ids = tokenizer.encode(
        text
    )

    # Truncate
    word_ids = word_ids[
        :MAX_WORD_LENGTH
    ]

    # Pad
    word_ids += (
        [tokenizer.pad_id]
        * (
            MAX_WORD_LENGTH
            - len(word_ids)
        )
    )

    return word_ids


# ============================================================
# 19. CHARACTER ENCODING
# ============================================================

def encode_characters(text):

    text = str(text).lower()

    char_ids = []

    for char in text:

        char_ids.append(
            char_to_id.get(
                char,
                CHAR_UNK_ID
            )
        )

    # Truncate
    char_ids = char_ids[
        :MAX_CHAR_LENGTH
    ]

    # Pad
    char_ids += (
        [CHAR_PAD_ID]
        * (
            MAX_CHAR_LENGTH
            - len(char_ids)
        )
    )

    return char_ids


# ============================================================
# 20. PREDICTION FUNCTION
# ============================================================

def predict_sentiment(text):

    # --------------------------------------------------------
    # WORD INPUT
    # --------------------------------------------------------

    word_ids = encode_words(
        text
    )


    # --------------------------------------------------------
    # CHARACTER INPUT
    # --------------------------------------------------------

    char_ids = encode_characters(
        text
    )


    # --------------------------------------------------------
    # WORD TENSOR
    # --------------------------------------------------------

    word_input = torch.tensor(
        [word_ids],
        dtype=torch.long
    ).to(device)


    # --------------------------------------------------------
    # CHARACTER TENSOR
    # --------------------------------------------------------

    char_input = torch.tensor(
        [char_ids],
        dtype=torch.long
    ).to(device)


    # --------------------------------------------------------
    # MODEL PREDICTION
    # --------------------------------------------------------

    with torch.no_grad():

        outputs = model(
            word_input,
            char_input
        )


        probabilities = torch.softmax(
            outputs,
            dim=1
        )[0]


        predicted_id = torch.argmax(
            probabilities
        ).item()


    # --------------------------------------------------------
    # RETURN RESULT
    # --------------------------------------------------------

    return {

        "sentiment": LABELS[
            predicted_id
        ],

        "negative": probabilities[
            0
        ].item(),

        "neutral": probabilities[
            1
        ].item(),

        "positive": probabilities[
            2
        ].item()
    }


# ============================================================
# 21. INTERACTIVE PREDICTION
# ============================================================

if __name__ == "__main__":

    print("\n" + "=" * 60)

    print(
        "HINGLISH SENTIMENT ANALYZER"
    )

    print("=" * 60)

    print(
        "\nFinal Model: "
        "Hybrid Word + Character GRU"
    )

    print(
        "GRU Layers: 1"
    )

    print(
        "\nWord + Character information "
        "will be used for prediction."
    )

    print(
        "\nType a Hinglish sentence."
    )

    print(
        "Type 'exit' to stop."
    )


    while True:

        # ----------------------------------------------------
        # INPUT
        # ----------------------------------------------------

        text = input(
            "\nEnter text: "
        ).strip()


        # ----------------------------------------------------
        # EXIT
        # ----------------------------------------------------

        if text.lower() == "exit":

            print(
                "\nExiting..."
            )

            break


        # ----------------------------------------------------
        # EMPTY INPUT
        # ----------------------------------------------------

        if not text:

            print(
                "Please enter some text."
            )

            continue


        # ----------------------------------------------------
        # PREDICT
        # ----------------------------------------------------

        result = predict_sentiment(
            text
        )


        # ----------------------------------------------------
        # DISPLAY RESULT
        # ----------------------------------------------------

        print(
            "\n" + "-" * 60
        )

        print(
            f"Sentiment: "
            f"{result['sentiment']}"
        )

        print(
            "\nProbabilities:"
        )

        print(
            f"Negative: "
            f"{result['negative']:.2%}"
        )

        print(
            f"Neutral:  "
            f"{result['neutral']:.2%}"
        )

        print(
            f"Positive: "
            f"{result['positive']:.2%}"
        )

        print(
            "-" * 60
        )