from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from dataset import train_loader, val_loader, tokenizer
from lstm_model import LSTMSentimentClassifier


# ============================================================
# 1. DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ============================================================
# 2. TUNING CONFIGURATIONS
# ============================================================

CONFIGURATIONS = [

    {
        "learning_rate": 0.001,
        "hidden_dim": 128,
        "dropout": 0.3
    },

    {
        "learning_rate": 0.0005,
        "hidden_dim": 128,
        "dropout": 0.3
    },

    {
        "learning_rate": 0.001,
        "hidden_dim": 64,
        "dropout": 0.3
    },

    {
        "learning_rate": 0.001,
        "hidden_dim": 128,
        "dropout": 0.5
    }

]


# ============================================================
# 3. TRAINING SETTINGS
# ============================================================

EPOCHS = 10
PATIENCE = 3

NUM_LAYERS = 2
EMBEDDING_DIM = 128
NUM_CLASSES = 3


# ============================================================
# 4. VALIDATION FUNCTION
# ============================================================

def validate(model, criterion):

    model.eval()

    total_loss = 0

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for input_ids, labels in val_loader:

            input_ids = input_ids.to(device)
            labels = labels.to(device)

            outputs = model(input_ids)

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

    accuracy = (
        sum(
            p == y
            for p, y in zip(
                all_predictions,
                all_labels
            )
        )
        / len(all_labels)
    )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return average_loss, accuracy, macro_f1


# ============================================================
# 5. TRAIN ONE CONFIGURATION
# ============================================================

def train_configuration(config, config_number):

    print("\n" + "=" * 60)

    print(
        f"CONFIGURATION {config_number}"
    )

    print("=" * 60)

    print(
        f"Learning Rate: {config['learning_rate']}"
    )

    print(
        f"Hidden Dimension: {config['hidden_dim']}"
    )

    print(
        f"Dropout: {config['dropout']}"
    )

    print(
        f"Number of LSTM Layers: {NUM_LAYERS}"
    )


    # --------------------------------------------------------
    # CREATE MODEL
    # --------------------------------------------------------

    model = LSTMSentimentClassifier(

        vocab_size=len(tokenizer),

        embedding_dim=EMBEDDING_DIM,

        hidden_dim=config[
            "hidden_dim"
        ],

        num_layers=NUM_LAYERS,

        num_classes=NUM_CLASSES,

        dropout=config[
            "dropout"
        ]
    )

    model = model.to(device)


    # --------------------------------------------------------
    # LOSS
    # --------------------------------------------------------

    criterion = nn.CrossEntropyLoss()


    # --------------------------------------------------------
    # OPTIMIZER
    # --------------------------------------------------------

    optimizer = torch.optim.Adam(

        model.parameters(),

        lr=config[
            "learning_rate"
        ]
    )


    best_f1 = 0.0

    epochs_without_improvement = 0


    # --------------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------------

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0

        correct = 0
        total = 0


        for input_ids, labels in train_loader:

            input_ids = input_ids.to(device)
            labels = labels.to(device)


            optimizer.zero_grad()


            outputs = model(
                input_ids
            )


            loss = criterion(
                outputs,
                labels
            )


            loss.backward()


            optimizer.step()


            total_loss += loss.item()


            predictions = torch.argmax(
                outputs,
                dim=1
            )


            correct += (
                predictions == labels
            ).sum().item()


            total += labels.size(0)


        train_loss = (
            total_loss
            / len(train_loader)
        )


        train_accuracy = (
            correct / total
        )


        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        val_loss, val_accuracy, val_f1 = (
            validate(
                model,
                criterion
            )
        )


        print(
            f"\nEpoch {epoch + 1}/{EPOCHS}"
        )

        print(
            f"Train Loss:          "
            f"{train_loss:.4f}"
        )

        print(
            f"Train Accuracy:      "
            f"{train_accuracy:.4f}"
        )

        print(
            f"Validation Loss:     "
            f"{val_loss:.4f}"
        )

        print(
            f"Validation Accuracy: "
            f"{val_accuracy:.4f}"
        )

        print(
            f"Validation Macro F1: "
            f"{val_f1:.4f}"
        )


        # ----------------------------------------------------
        # EARLY STOPPING
        # ----------------------------------------------------

        if val_f1 > best_f1:

            best_f1 = val_f1

            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1


        if (
            epochs_without_improvement
            >= PATIENCE
        ):

            print(
                "Early stopping."
            )

            break


    return best_f1


# ============================================================
# 6. RUN HYPERPARAMETER TUNING
# ============================================================

print("\n" + "=" * 60)
print("LSTM HYPERPARAMETER TUNING")
print("=" * 60)

print(
    f"\nTesting {len(CONFIGURATIONS)} configurations."
)

print(
    "\nEvaluation metric: Validation Macro F1"
)


results = []


for index, config in enumerate(
    CONFIGURATIONS,
    start=1
):

    best_f1 = train_configuration(
        config,
        index
    )

    results.append({

        "configuration": index,

        "learning_rate": config[
            "learning_rate"
        ],

        "hidden_dim": config[
            "hidden_dim"
        ],

        "dropout": config[
            "dropout"
        ],

        "best_validation_macro_f1": best_f1
    })


# ============================================================
# 7. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 60)
print("HYPERPARAMETER TUNING RESULTS")
print("=" * 60)


for result in results:

    print(
        f"\nConfiguration "
        f"{result['configuration']}"
    )

    print(
        f"Learning Rate: "
        f"{result['learning_rate']}"
    )

    print(
        f"Hidden Dimension: "
        f"{result['hidden_dim']}"
    )

    print(
        f"Dropout: "
        f"{result['dropout']}"
    )

    print(
        f"Best Validation Macro F1: "
        f"{result['best_validation_macro_f1']:.4f}"
    )


# ============================================================
# 8. FIND BEST CONFIGURATION
# ============================================================

best_result = max(
    results,
    key=lambda x:
    x["best_validation_macro_f1"]
)


print("\n" + "=" * 60)
print("BEST LSTM CONFIGURATION")
print("=" * 60)

print(
    f"Configuration: "
    f"{best_result['configuration']}"
)

print(
    f"Learning Rate: "
    f"{best_result['learning_rate']}"
)

print(
    f"Hidden Dimension: "
    f"{best_result['hidden_dim']}"
)

print(
    f"Dropout: "
    f"{best_result['dropout']}"
)

print(
    f"Number of Layers: "
    f"{NUM_LAYERS}"
)

print(
    f"Best Validation Macro F1: "
    f"{best_result['best_validation_macro_f1']:.4f}"
)

print("\n" + "=" * 60)
print("LSTM HYPERPARAMETER TUNING COMPLETE")
print("=" * 60)