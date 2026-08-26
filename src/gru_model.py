import torch
import torch.nn as nn


class GRUSentimentClassifier(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        hidden_dim=128,
        num_layers=1,
        num_classes=3,
        dropout=0.3
    ):
        super().__init__()

        # --------------------------------------------------
        # 1. EMBEDDING LAYER
        # --------------------------------------------------

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=0
        )

        # --------------------------------------------------
        # 2. GRU LAYER
        # --------------------------------------------------

        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        # --------------------------------------------------
        # 3. DROPOUT
        # --------------------------------------------------

        self.dropout = nn.Dropout(dropout)

        # --------------------------------------------------
        # 4. CLASSIFICATION LAYER
        # --------------------------------------------------

        self.fc = nn.Linear(
            hidden_dim,
            num_classes
        )

    def forward(self, input_ids):

        # input_ids:
        # [batch_size, sequence_length]

        embedded = self.embedding(input_ids)

        # embedded:
        # [batch_size, sequence_length, embedding_dim]

        output, hidden = self.gru(
            embedded
        )

        # hidden:
        # [num_layers, batch_size, hidden_dim]

        final_hidden = hidden[-1]

        # final_hidden:
        # [batch_size, hidden_dim]

        final_hidden = self.dropout(
            final_hidden
        )

        # Convert hidden representation
        # into sentiment scores
        logits = self.fc(
            final_hidden
        )

        # logits:
        # [batch_size, num_classes]

        return logits


# --------------------------------------------------
# TEST THE MODEL
# --------------------------------------------------

if __name__ == "__main__":

    vocab_size = 2207

    model = GRUSentimentClassifier(
        vocab_size=vocab_size
    )

    print(model)

    # Fake batch:
    # 32 sentences × 30 tokens
    sample_input = torch.randint(
        0,
        vocab_size,
        (32, 30)
    )

    output = model(
        sample_input
    )

    print("\nInput shape:")
    print(sample_input.shape)

    print("\nOutput shape:")
    print(output.shape)
    