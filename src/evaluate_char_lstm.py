from pathlib import Path

import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from char_dataset import test_loader
from char_lstm_model import CharacterLSTMSentimentClassifier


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
    Path(__file__).resolve().parent.parent
)

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "char_lstm_model.pth"
)


# ============================================================
# 3. CHARACTER VOCABULARY INFORMATION
# ============================================================

VOCAB_SIZE = 79


# ============================================================
# 4. CREATE MODEL
# ============================================================

model = CharacterLSTMSentimentClassifier(
    vocab_size=VOCAB_SIZE,
    embedding_dim=64,
    hidden_dim=128,
    num_layers=1,
    num_classes=3,
    dropout=0.3
)


# ============================================================
# 5. LOAD TRAINED MODEL
# ============================================================

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)

model = model.to(device)

model.eval()


print(
    "Model loaded from:"
)

print(MODEL_PATH)


# ============================================================
# 6. PREDICTIONS
# ============================================================

all_predictions = []
all_labels = []


with torch.no_grad():

    for input_ids, labels in test_loader:

        input_ids = input_ids.to(device)
        labels = labels.to(device)

        outputs = model(
            input_ids
        )

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.cpu().numpy()
        )


# ============================================================
# 7. METRICS
# ============================================================

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

precision = precision_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)


# ============================================================
# 8. RESULTS
# ============================================================

print("\n" + "=" * 60)
print("CHARACTER LSTM TEST RESULTS")
print("=" * 60)

print(
    f"Accuracy:  {accuracy:.4f}"
)

print(
    f"Precision: {precision:.4f}"
)

print(
    f"Recall:    {recall:.4f}"
)

print(
    f"Macro F1:  {macro_f1:.4f}"
)


# ============================================================
# 9. CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=[
            "Negative",
            "Neutral",
            "Positive"
        ],
        zero_division=0
    )
)


# ============================================================
# 10. CONFUSION MATRIX
# ============================================================

matrix = confusion_matrix(
    all_labels,
    all_predictions
)


print("\n" + "=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

print(matrix)

print("\nRows = Actual")
print("Columns = Predicted")

print(
    "\n          Negative  Neutral  Positive"
)

print(
    f"Negative  "
    f"{matrix[0][0]:8d} "
    f"{matrix[0][1]:8d} "
    f"{matrix[0][2]:8d}"
)

print(
    f"Neutral   "
    f"{matrix[1][0]:8d} "
    f"{matrix[1][1]:8d} "
    f"{matrix[1][2]:8d}"
)

print(
    f"Positive  "
    f"{matrix[2][0]:8d} "
    f"{matrix[2][1]:8d} "
    f"{matrix[2][2]:8d}"
)