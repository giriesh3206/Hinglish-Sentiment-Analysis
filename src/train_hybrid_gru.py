from pathlib import Path

import torch
import torch.nn as nn

from sklearn.metrics import f1_score

from hybrid_dataset import (
    train_loader,
    val_loader,
    train_dataset,
    WORD_VOCAB_SIZE,
    CHAR_VOCAB_SIZE
)

from hybrid_gru_model import (
    HybridGRUSentimentClassifier
)


# ============================================================
# 1. DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(
    "Using device:",
    device
)


# ============================================================
# 2. DATASET INFORMATION
# ============================================================

print("\n" + "=" * 60)

print(
    "HYBRID GRU TRAINING DATA"
)

print("=" * 60)

print(
    "Training samples:",
    len(train_dataset)
)

print(
    "Word vocabulary size:",
    WORD_VOCAB_SIZE
)

print(
    "Character vocabulary size:",
    CHAR_VOCAB_SIZE
)


# ============================================================
# 3. CREATE MODEL
# ============================================================

model = HybridGRUSentimentClassifier(

    word_vocab_size=WORD_VOCAB_SIZE,

    char_vocab_size=CHAR_VOCAB_SIZE,

    word_embedding_dim=128,

    char_embedding_dim=64,

    word_hidden_dim=128,

    char_hidden_dim=128,

    num_layers=1,

    num_classes=3,

    dropout=0.3
)


model = model.to(
    device
)


# ============================================================
# 4. CALCULATE CLASS WEIGHTS
# ============================================================
#
# Calculate from the AUGMENTED training dataset.
#
# We do NOT hard-code the old 399/1370/946 values.
# ============================================================

labels = train_dataset.labels


negative_count = labels.count(
    0
)

neutral_count = labels.count(
    1
)

positive_count = labels.count(
    2
)


total_samples = len(
    labels
)

num_classes = 3


class_weights = torch.tensor(

    [
        total_samples
        / (
            num_classes
            * negative_count
        ),

        total_samples
        / (
            num_classes
            * neutral_count
        ),

        total_samples
        / (
            num_classes
            * positive_count
        )
    ],

    dtype=torch.float

).to(
    device
)


print(
    "\n" + "=" * 60
)

print(
    "CLASS DISTRIBUTION"
)

print("=" * 60)

print(
    f"Negative: {negative_count}"
)

print(
    f"Neutral:  {neutral_count}"
)

print(
    f"Positive: {positive_count}"
)


print(
    "\n" + "=" * 60
)

print(
    "CLASS WEIGHTS"
)

print("=" * 60)

print(
    f"Negative: "
    f"{class_weights[0].item():.4f}"
)

print(
    f"Neutral:  "
    f"{class_weights[1].item():.4f}"
)

print(
    f"Positive: "
    f"{class_weights[2].item():.4f}"
)


# ============================================================
# 5. LOSS
# ============================================================

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)


# ============================================================
# 6. OPTIMIZER
# ============================================================

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# ============================================================
# 7. TRAINING SETTINGS
# ============================================================

EPOCHS = 15

PATIENCE = 3


# ============================================================
# 8. MODEL PATH
# ============================================================

MODEL_DIR = (
    Path(__file__)
    .resolve()
    .parent
    .parent
    / "models"
)


MODEL_DIR.mkdir(
    exist_ok=True
)


MODEL_PATH = (
    MODEL_DIR
    / "hybrid_gru_model.pth"
)


# ============================================================
# 9. TRAIN ONE EPOCH
# ============================================================

def train_one_epoch():

    model.train()

    total_loss = 0.0

    correct = 0

    total = 0


    for (
        word_input_ids,
        char_input_ids,
        labels
    ) in train_loader:

        word_input_ids = (
            word_input_ids
            .to(device)
        )

        char_input_ids = (
            char_input_ids
            .to(device)
        )

        labels = (
            labels
            .to(device)
        )


        # ----------------------------------------------------
        # Clear gradients
        # ----------------------------------------------------

        optimizer.zero_grad()


        # ----------------------------------------------------
        # Forward pass
        # ----------------------------------------------------

        outputs = model(
            word_input_ids,
            char_input_ids
        )


        # ----------------------------------------------------
        # Loss
        # ----------------------------------------------------

        loss = criterion(
            outputs,
            labels
        )


        # ----------------------------------------------------
        # Backpropagation
        # ----------------------------------------------------

        loss.backward()


        # ----------------------------------------------------
        # Update weights
        # ----------------------------------------------------

        optimizer.step()


        # ----------------------------------------------------
        # Statistics
        # ----------------------------------------------------

        total_loss += (
            loss.item()
        )


        predictions = torch.argmax(
            outputs,
            dim=1
        )


        correct += (
            predictions == labels
        ).sum().item()


        total += (
            labels.size(0)
        )


    average_loss = (
        total_loss
        / len(train_loader)
    )


    accuracy = (
        correct
        / total
    )


    return (
        average_loss,
        accuracy
    )


# ============================================================
# 10. VALIDATION
# ============================================================

def validate():

    model.eval()

    total_loss = 0.0

    all_predictions = []

    all_labels = []


    with torch.no_grad():

        for (
            word_input_ids,
            char_input_ids,
            labels
        ) in val_loader:

            word_input_ids = (
                word_input_ids
                .to(device)
            )

            char_input_ids = (
                char_input_ids
                .to(device)
            )

            labels = (
                labels
                .to(device)
            )


            # ------------------------------------------------
            # Forward
            # ------------------------------------------------

            outputs = model(
                word_input_ids,
                char_input_ids
            )


            # ------------------------------------------------
            # Loss
            # ------------------------------------------------

            loss = criterion(
                outputs,
                labels
            )


            total_loss += (
                loss.item()
            )


            # ------------------------------------------------
            # Prediction
            # ------------------------------------------------

            predictions = torch.argmax(
                outputs,
                dim=1
            )


            all_predictions.extend(
                predictions
                .cpu()
                .numpy()
            )


            all_labels.extend(
                labels
                .cpu()
                .numpy()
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

    ) / len(
        all_labels
    )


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
# 11. START TRAINING
# ============================================================

print(
    "\n" + "=" * 60
)

print(
    "STARTING AUGMENTED HYBRID GRU TRAINING"
)

print("=" * 60)


print(
    "\nHyperparameters:"
)

print(
    "Word Embedding:     128"
)

print(
    "Character Embedding: 64"
)

print(
    "Word Hidden:         128"
)

print(
    "Character Hidden:    128"
)

print(
    "GRU Layers:          1"
)

print(
    "Dropout:             0.3"
)

print(
    "Learning Rate:       0.001"
)

print(
    "Epochs:              15"
)

print(
    "Early Stopping:      3 epochs"
)


# ============================================================
# 12. TRAINING LOOP
# ============================================================

best_val_f1 = 0.0

epochs_without_improvement = 0


for epoch in range(
    EPOCHS
):


    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    train_loss, train_accuracy = (
        train_one_epoch()
    )


    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    (
        val_loss,
        val_accuracy,
        val_f1
    ) = validate()


    # --------------------------------------------------------
    # Display
    # --------------------------------------------------------

    print(
        f"\nEpoch "
        f"{epoch + 1}/{EPOCHS}"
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
            f"✓ Best augmented "
            f"Hybrid GRU saved "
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
# 13. COMPLETE
# ============================================================

print(
    "\n" + "=" * 60
)

print(
    "AUGMENTED HYBRID GRU TRAINING COMPLETE"
)

print("=" * 60)


print(
    f"Best Validation Macro F1: "
    f"{best_val_f1:.4f}"
)


print(
    f"Best model location: "
    f"{MODEL_PATH}"
)

print(
    "\nValidation and test data remained unchanged."
)