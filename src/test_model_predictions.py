from pathlib import Path
import json

import torch

from tokenizer import WordTokenizer
from lstm_model import LSTMSentimentClassifier
from gru_model import GRUSentimentClassifier


# ============================================================
# 1. DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ============================================================
# 2. PATHS
# ============================================================

BASE_DIR = (
    Path(__file__)
    .resolve()
    .parent
    .parent
)

VOCAB_PATH = (
    BASE_DIR
    / "models"
    / "vocabulary.json"
)

LSTM_PATH = (
    BASE_DIR
    / "models"
    / "lstm_model.pth"
)

GRU_PATH = (
    BASE_DIR
    / "models"
    / "gru_model.pth"
)


# ============================================================
# 3. LOAD VOCABULARY
# ============================================================

with open(
    VOCAB_PATH,
    "r",
    encoding="utf-8"
) as file:

    vocabulary_data = json.load(file)


tokenizer = WordTokenizer(
    min_frequency=vocabulary_data[
        "min_frequency"
    ]
)


tokenizer.word_to_id = {
    word: int(word_id)
    for word, word_id
    in vocabulary_data[
        "word_to_id"
    ].items()
}


tokenizer.id_to_word = {
    int(word_id): word
    for word, word_id
    in vocabulary_data[
        "word_to_id"
    ].items()
}


# ============================================================
# 4. CREATE LSTM
# ============================================================

lstm = LSTMSentimentClassifier(
    vocab_size=len(tokenizer),
    embedding_dim=128,
    hidden_dim=128,
    num_layers=2,
    num_classes=3,
    dropout=0.5
)

lstm.load_state_dict(
    torch.load(
        LSTM_PATH,
        map_location=device
    )
)

lstm = lstm.to(device)
lstm.eval()


# ============================================================
# 5. CREATE GRU
# ============================================================

gru = GRUSentimentClassifier(
    vocab_size=len(tokenizer),
    embedding_dim=128,
    hidden_dim=128,
    num_layers=2,
    num_classes=3,
    dropout=0.5
)

gru.load_state_dict(
    torch.load(
        GRU_PATH,
        map_location=device
    )
)

gru = gru.to(device)
gru.eval()


# ============================================================
# 6. LABELS
# ============================================================

LABELS = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}


# ============================================================
# 7. ENCODE TEXT
# ============================================================

def encode_text(text):

    ids = tokenizer.encode(
        text
    )

    MAX_LENGTH = 30

    ids = ids[:MAX_LENGTH]

    ids += (
        [tokenizer.pad_id]
        * (
            MAX_LENGTH
            - len(ids)
        )
    )

    return torch.tensor(
        [ids],
        dtype=torch.long
    ).to(device)


# ============================================================
# 8. PREDICT
# ============================================================

def predict(model, text):

    input_ids = encode_text(
        text
    )

    with torch.no_grad():

        outputs = model(
            input_ids
        )

        probabilities = torch.softmax(
            outputs,
            dim=1
        )[0]

        predicted_id = torch.argmax(
            probabilities
        ).item()

    return (
        LABELS[predicted_id],
        probabilities.cpu().tolist()
    )


# ============================================================
# 9. TEST SENTENCES
# ============================================================

sentences = [

    "yeh movie bakwas hai",

    "mujhe movie bilkul pasand nahi aayi",

    "bahut kharab film hai",

    "movie okay hai",

    "yeh movie bahut acchi hai",

    "movie ekdum mast hai",

    "bekaar movie hai",

    "bahut achhi film hai"

]


# ============================================================
# 10. TEST MODELS
# ============================================================

print("\n" + "=" * 70)
print("MODEL PREDICTION DIAGNOSTIC")
print("=" * 70)


for text in sentences:

    lstm_prediction, lstm_probs = predict(
        lstm,
        text
    )

    gru_prediction, gru_probs = predict(
        gru,
        text
    )

    print("\n" + "-" * 70)

    print("Text:")
    print(text)

    print("\nLSTM:")
    print(
        f"Prediction: {lstm_prediction}"
    )

    print(
        f"Negative: {lstm_probs[0]:.2%}"
    )

    print(
        f"Neutral:  {lstm_probs[1]:.2%}"
    )

    print(
        f"Positive: {lstm_probs[2]:.2%}"
    )

    print("\nGRU:")
    print(
        f"Prediction: {gru_prediction}"
    )

    print(
        f"Negative: {gru_probs[0]:.2%}"
    )

    print(
        f"Neutral:  {gru_probs[1]:.2%}"
    )

    print(
        f"Positive: {gru_probs[2]:.2%}"
    )


print("\n" + "=" * 70)
print("DIAGNOSTIC COMPLETE")
print("=" * 70)