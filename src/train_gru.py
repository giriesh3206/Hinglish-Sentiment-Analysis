from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from dataset import train_loader, val_loader, tokenizer
from gru_model import GRUSentimentClassifier


# ============================================================
# 1. DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ============================================================
# 2. HYPERPARAMETERS
# ============================================================

EMBEDDING_DIM = 128
HIDDEN_DIM = 128
NUM_LAYERS = 2
NUM_CLASSES = 3

DROPOUT = 0.5
LEARNING_RATE = 0.001

EPOCHS = 15
PATIENCE = 3


# ============================================================
# 3. CREATE 2-LAYER GRU
# ============================================================

model = GRUSentimentClassifier(
    vocab_size=len(tokenizer),
    embedding_dim=EMBEDDING_DIM,
    hidden_dim=HIDDEN_DIM,
    num_layers=NUM_LAYERS,
    num_classes=NUM_CLASSES,
    dropout=DROPOUT
)

model = model.to(device)


# ============================================================
# 4. DISPLAY CONFIGURATION
# ============================================================

print("\n" + "=" * 60)
print("STARTING TUNED 2-LAYER GRU TRAINING")
print("=" * 60)

print("\nHyperparameters:")

print(
    f"Embedding Dimension: {EMBEDDING_DIM}"
)

print(
    f"Hidden Dimension:    {HIDDEN_DIM}"
)

print(
    f"GRU Layers:          {NUM_LAYERS}"
)

print(
    f"Dropout:             {DROPOUT}"
)

print(
    f"Learning Rate:       {LEARNING_RATE}"
)

print(
    f"Epochs:              {EPOCHS}"
)

print(
    f"Early Stopping:      {PATIENCE} epochs"
)


# ============================================================
# 5. CLASS WEIGHTS
# ============================================================

# Training dataset class counts:
#
# Negative = 399
# Neutral  = 1370
# Positive = 946
#
# Neutral is the majority class.
# Higher weights are therefore assigned
# to the less frequent classes.

class_weights = torch.tensor(
    [
        1370 / 399,     # Negative
        1370 / 1370,    # Neutral
        1370 / 946      # Positive
    ],
    dtype=torch.float
).to(device)


print("\n" + "=" * 60)
print("CLASS WEIGHTS")
print("=" * 60)

print(
    f"Negative: {class_weights[0].item():.4f}"
)

print(
    f"Neutral:  {class_weights[1].item():.4f}"
)

print(
    f"Positive: {class_weights[2].item():.4f}"
)


# ============================================================
# 6. LOSS FUNCTION
# ============================================================

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)


# ============================================================
# 7. OPTIMIZER
# ============================================================

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ============================================================
# 8. MODEL SAVE PATH
# ============================================================

MODEL_DIR = (
    Path(__file__).resolve().parent.parent
    / "models"
)

MODEL_DIR.mkdir(
    exist_ok=True
)

MODEL_PATH = (
    MODEL_DIR
    / "gru_model.pth"
)


# ============================================================
# 9. TRAIN ONE EPOCH
# ============================================================

def train_one_epoch():

    model.train()

    total_loss = 0

    correct = 0
    total = 0

    for input_ids, labels in train_loader:

        input_ids = input_ids.to(device)
        labels = labels.to(device)

        # Clear previous gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(
            input_ids
        )

        # Calculate weighted loss
        loss = criterion(
            outputs,
            labels
        )

        # Backpropagation
        loss.backward()

        # Update model parameters
        optimizer.step()

        # Track loss
        total_loss += loss.item()

        # Predictions
        predictions = torch.argmax(
            outputs,
            dim=1
        )

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)


    average_loss = (
        total_loss
        / len(train_loader)
    )

    accuracy = (
        correct
        / total
    )

    return average_loss, accuracy


# ============================================================
# 10. VALIDATION
# ============================================================

def validate():

    model.eval()

    total_loss = 0

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for input_ids, labels in val_loader:

            input_ids = input_ids.to(device)
            labels = labels.to(device)

            # Forward pass
            outputs = model(
                input_ids
            )

            # Validation loss
            loss = criterion(
                outputs,
                labels
            )

            total_loss += loss.item()

            # Predictions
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


    average_loss = (
        total_loss
        / len(val_loader)
    )

    accuracy = sum(
        p == y
        for p, y in zip(
            all_predictions,
            all_labels
        )
    ) / len(all_labels)


    # Macro F1 gives equal importance
    # to Negative, Neutral and Positive.
    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return (
        average_loss,
        accuracy,
        macro_f1
    )


# ============================================================
# 11. TRAINING LOOP
# ============================================================

best_val_f1 = 0.0

epochs_without_improvement = 0


for epoch in range(EPOCHS):

    train_loss, train_accuracy = (
        train_one_epoch()
    )

    val_loss, val_accuracy, val_f1 = (
        validate()
    )


    print(
        f"\nEpoch {epoch + 1}/{EPOCHS}"
    )

    print(
        f"Train Loss:           "
        f"{train_loss:.4f}"
    )

    print(
        f"Train Accuracy:       "
        f"{train_accuracy:.4f}"
    )

    print(
        f"Validation Loss:      "
        f"{val_loss:.4f}"
    )

    print(
        f"Validation Accuracy:  "
        f"{val_accuracy:.4f}"
    )

    print(
        f"Validation Macro F1:  "
        f"{val_f1:.4f}"
    )


    # ========================================================
    # SAVE BEST MODEL
    # ========================================================

    if val_f1 > best_val_f1:

        best_val_f1 = val_f1

        epochs_without_improvement = 0

        torch.save(
            model.state_dict(),
            MODEL_PATH
        )

        print(
            f"✓ Best tuned GRU saved "
            f"(Validation Macro F1: "
            f"{val_f1:.4f})"
        )

    else:

        epochs_without_improvement += 1

        print(
            f"No improvement "
            f"({epochs_without_improvement}/"
            f"{PATIENCE})"
        )


    # ========================================================
    # EARLY STOPPING
    # ========================================================

    if (
        epochs_without_improvement
        >= PATIENCE
    ):

        print(
            "\nEarly stopping triggered."
        )

        break


# ============================================================
# 12. TRAINING COMPLETE
# ============================================================

print("\n" + "=" * 60)
print("TUNED 2-LAYER GRU TRAINING COMPLETE")
print("=" * 60)

print(
    f"Best Validation Macro F1: "
    f"{best_val_f1:.4f}"
)

print(
    f"Best model location: "
    f"{MODEL_PATH}"
)