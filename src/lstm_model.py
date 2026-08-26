import torch
import torch.nn as nn


class LSTMSentimentClassifier(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        hidden_dim=128,
        num_layers=2,
        num_classes=3,
        dropout=0.3
    ):
        super().__init__()

        # Embedding layer
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=0
        )

        # Two-layer LSTM
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # Classification layer
        self.fc = nn.Linear(
            hidden_dim,
            num_classes
        )

    def forward(self, input_ids):

        # input_ids:
        # [batch_size, sequence_length]

        embedded = self.embedding(
            input_ids
        )

        # embedded:
        # [batch_size, sequence_length, embedding_dim]

        output, (hidden, cell) = self.lstm(
            embedded
        )

        # hidden:
        # [num_layers, batch_size, hidden_dim]

        # Take the final LSTM layer's hidden state
        final_hidden = hidden[-1]

        # final_hidden:
        # [batch_size, hidden_dim]

        final_hidden = self.dropout(
            final_hidden
        )

        logits = self.fc(
            final_hidden
        )

        # logits:
        # [batch_size, num_classes]

        return logits


if __name__ == "__main__":

    # Test the 2-layer LSTM

    vocab_size = 2207

    model = LSTMSentimentClassifier(
        vocab_size=vocab_size,
        num_layers=2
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