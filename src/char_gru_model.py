import torch
import torch.nn as nn


class CharacterGRUSentimentClassifier(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim=64,
        hidden_dim=128,
        num_layers=1,
        num_classes=3,
        dropout=0.3
    ):

        super().__init__()

        # --------------------------------------------------
        # 1. CHARACTER EMBEDDING
        # --------------------------------------------------

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=0
        )

        # --------------------------------------------------
        # 2. GRU
        # --------------------------------------------------

        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=(
                dropout
                if num_layers > 1
                else 0
            )
        )

        # --------------------------------------------------
        # 3. DROPOUT
        # --------------------------------------------------

        self.dropout = nn.Dropout(
            dropout
        )

        # --------------------------------------------------
        # 4. CLASSIFIER
        # --------------------------------------------------

        self.fc = nn.Linear(
            hidden_dim,
            num_classes
        )

    # --------------------------------------------------
    # FORWARD PASS
    # --------------------------------------------------

    def forward(self, input_ids):

        # input shape:
        # [batch_size, sequence_length]

        embedded = self.embedding(
            input_ids
        )

        # embedded shape:
        # [batch_size, sequence_length, embedding_dim]

        output, hidden = self.gru(
            embedded
        )

        # hidden shape:
        # [num_layers, batch_size, hidden_dim]

        # Take final GRU hidden state
        final_hidden = hidden[-1]

        # Dropout
        final_hidden = self.dropout(
            final_hidden
        )

        # Classification
        logits = self.fc(
            final_hidden
        )

        return logits


# --------------------------------------------------
# TEST MODEL
# --------------------------------------------------

if __name__ == "__main__":

    from char_dataset import (
        train_loader,
        VOCAB_SIZE
    )

    # Create model

    model = CharacterGRUSentimentClassifier(
        vocab_size=VOCAB_SIZE,
        embedding_dim=64,
        hidden_dim=128,
        num_layers=1,
        num_classes=3,
        dropout=0.3
    )

    print("=" * 60)
    print("CHARACTER GRU MODEL")
    print("=" * 60)

    print(model)

    # Get one batch

    inputs, labels = next(
        iter(train_loader)
    )

    # Forward pass

    outputs = model(
        inputs
    )

    print("\nInput shape:")
    print(inputs.shape)

    print("\nOutput shape:")
    print(outputs.shape)

    print("\nExpected output:")
    print("(batch_size, 3)")