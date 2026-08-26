from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from char_dataset import (
    train_loader,
    val_loader,
    VOCAB_SIZE
)

from char_lstm_model import (
    CharacterLSTMSentimentClassifier
)


# --------------------------------------------------
# 1. DEVICE
# --------------------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# --------------------------------------------------
# 2. CREATE MODEL
# --------------------------------------------------

model = CharacterLSTMSentimentClassifier(
    vocab_size=VOCAB_SIZE,
    embedding_dim=64,
    hidden_dim=128,
    num_layers=1,
    num_classes=3,
    dropout=0.3
)

model = model.to(device)


# --------------------------------------------------
# 3. LOSS FUNCTION
# --------------------------------------------------

criterion = nn.CrossEntropyLoss()


# --------------------------------------------------
# 4. OPTIMIZER
# --------------------------------------------------

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# --------------------------------------------------
# 5. TRAINING SETTINGS
# --------------------------------------------------

EPOCHS = 15
PATIENCE = 3


# --------------------------------------------------
# 6. MODEL PATH
# --------------------------------------------------

MODEL_DIR = (
    Path(__file__).resolve().parent.parent
    / "models"
)

MODEL_DIR.mkdir(
    exist_ok=True
)

MODEL_PATH = (
    MODEL_DIR / "char_lstm_model.pth"
)


# --------------------------------------------------
# 7. TRAIN ONE EPOCH
# --------------------------------------------------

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

        # Calculate loss
        loss = criterion(
            outputs,
            labels
        )

        # Backpropagation
        loss.backward()

        # Update weights
        optimizer.step()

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
        total_loss / len(train_loader)
    )

    accuracy = correct / total

    return average_loss, accuracy


# --------------------------------------------------
# 8. VALIDATION
# --------------------------------------------------

def validate():

    model.eval()

    total_loss = 0

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for input_ids, labels in val_loader:

            input_ids = input_ids.to(device)
            labels = labels.to(device)

            outputs = model(
                input_ids
            )

            loss = criterion(
                outputs,
                labels
            )

            total_loss += loss.item()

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
        total_loss / len(val_loader)
    )

    accuracy = sum(
        p == y
        for p, y in zip(
            all_predictions,
            all_labels
        )
    ) / len(all_labels)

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


# --------------------------------------------------
# 9. TRAINING LOOP
# --------------------------------------------------

print("\n" + "=" * 60)
print("STARTING CHARACTER LSTM TRAINING")
print("=" * 60)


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
        f"Train Loss:           {train_loss:.4f}"
    )

    print(
        f"Train Accuracy:       {train_accuracy:.4f}"
    )

    print(
        f"Validation Loss:      {val_loss:.4f}"
    )

    print(
        f"Validation Accuracy:  {val_accuracy:.4f}"
    )

    print(
        f"Validation Macro F1:  {val_f1:.4f}"
    )


    # --------------------------------------------------
    # SAVE BEST MODEL
    # --------------------------------------------------

    if val_f1 > best_val_f1:

        best_val_f1 = val_f1

        epochs_without_improvement = 0

        torch.save(
            model.state_dict(),
            MODEL_PATH
        )

        print(
            f"✓ Best model saved "
            f"(Validation Macro F1: "
            f"{val_f1:.4f})"
        )

    else:

        epochs_without_improvement += 1

        print(
            f"No improvement "
            f"({epochs_without_improvement}/{PATIENCE})"
        )


    # --------------------------------------------------
    # EARLY STOPPING
    # --------------------------------------------------

    if (
        epochs_without_improvement
        >= PATIENCE
    ):

        print(
            "\nEarly stopping triggered."
        )

        break


# --------------------------------------------------
# 10. COMPLETE
# --------------------------------------------------

print("\n" + "=" * 60)
print("CHARACTER LSTM TRAINING COMPLETE")
print("=" * 60)

print(
    f"Best Validation Macro F1: "
    f"{best_val_f1:.4f}"
)

print(
    f"Best model location: "
    f"{MODEL_PATH}"
)