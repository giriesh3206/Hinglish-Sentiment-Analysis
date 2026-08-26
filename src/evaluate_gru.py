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

from dataset import test_loader, tokenizer
from gru_model import GRUSentimentClassifier


# ============================================================
# 1. DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ============================================================
# 2. PATH
# ============================================================

BASE_DIR = (
    Path(__file__)
    .resolve()
    .parent
    .parent
)

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "gru_model.pth"
)


# ============================================================
# 3. CREATE 2-LAYER GRU
# ============================================================

model = GRUSentimentClassifier(
    vocab_size=len(tokenizer),
    embedding_dim=128,
    hidden_dim=128,

    # IMPORTANT:
    # The trained model contains TWO GRU layers.
    num_layers=2,

    num_classes=3,

    # Same dropout configuration used during training.
    dropout=0.5
)

model = model.to(device)


# ============================================================
# 4. DISPLAY MODEL ARCHITECTURE
# ============================================================

print("\nModel architecture:")
print(model)


# ============================================================
# 5. LOAD SAVED MODEL
# ============================================================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)


# ============================================================
# 6. DISPLAY SAVED GRU LAYERS
# ============================================================

print("\nSaved GRU layers found:")

for key in checkpoint.keys():

    if "gru" in key:

        print(key)


# ============================================================
# 7. LOAD MODEL WEIGHTS
# ============================================================

model.load_state_dict(
    checkpoint
)

model.eval()


print("\nModel loaded successfully from:")
print(MODEL_PATH)


# ============================================================
# 8. EVALUATE ON TEST SET
# ============================================================

all_predictions = []
all_labels = []


with torch.no_grad():

    for input_ids, labels in test_loader:

        input_ids = input_ids.to(device)
        labels = labels.to(device)

        # Forward pass
        outputs = model(
            input_ids
        )

        # Get predicted class
        predictions = torch.argmax(
            outputs,
            dim=1
        )

        # Store predictions
        all_predictions.extend(
            predictions.cpu().numpy()
        )

        # Store actual labels
        all_labels.extend(
            labels.cpu().numpy()
        )


# ============================================================
# 9. CALCULATE METRICS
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
# 10. DISPLAY TEST RESULTS
# ============================================================

print("\n" + "=" * 60)
print("2-LAYER GRU TEST RESULTS")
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
# 11. CLASSIFICATION REPORT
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
# 12. CONFUSION MATRIX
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


# ============================================================
# 13. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("FINAL GRU SUMMARY")
print("=" * 60)

print(
    f"Test Accuracy:  {accuracy:.4f}"
)

print(
    f"Test Precision: {precision:.4f}"
)

print(
    f"Test Recall:    {recall:.4f}"
)

print(
    f"Test Macro F1:  {macro_f1:.4f}"
)

print("=" * 60)