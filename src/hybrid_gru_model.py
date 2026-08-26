import torch
import torch.nn as nn


# --------------------------------------------------
# HYBRID WORD + CHARACTER GRU
# --------------------------------------------------

class HybridGRUSentimentClassifier(nn.Module):

    def __init__(
        self,
        word_vocab_size,
        char_vocab_size,
        word_embedding_dim=128,
        char_embedding_dim=64,
        word_hidden_dim=128,
        char_hidden_dim=128,
        num_layers=1,
        num_classes=3,
        dropout=0.3
    ):

        super().__init__()


        # --------------------------------------------------
        # 1. WORD EMBEDDING
        # --------------------------------------------------

        self.word_embedding = nn.Embedding(
            num_embeddings=word_vocab_size,
            embedding_dim=word_embedding_dim,
            padding_idx=0
        )


        # --------------------------------------------------
        # 2. CHARACTER EMBEDDING
        # --------------------------------------------------

        self.char_embedding = nn.Embedding(
            num_embeddings=char_vocab_size,
            embedding_dim=char_embedding_dim,
            padding_idx=0
        )


        # --------------------------------------------------
        # 3. WORD GRU
        # --------------------------------------------------

        self.word_gru = nn.GRU(
            input_size=word_embedding_dim,
            hidden_size=word_hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=(
                dropout
                if num_layers > 1
                else 0
            )
        )


        # --------------------------------------------------
        # 4. CHARACTER GRU
        # --------------------------------------------------

        self.char_gru = nn.GRU(
            input_size=char_embedding_dim,
            hidden_size=char_hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=(
                dropout
                if num_layers > 1
                else 0
            )
        )


        # --------------------------------------------------
        # 5. DROPOUT
        # --------------------------------------------------

        self.dropout = nn.Dropout(
            dropout
        )


        # --------------------------------------------------
        # 6. FINAL CLASSIFIER
        # --------------------------------------------------

        self.fc = nn.Linear(
            word_hidden_dim + char_hidden_dim,
            num_classes
        )


    # --------------------------------------------------
    # 7. FORWARD PASS
    # --------------------------------------------------

    def forward(
        self,
        word_input_ids,
        char_input_ids
    ):

        # --------------------------------------------------
        # WORD BRANCH
        # --------------------------------------------------

        word_embedded = self.word_embedding(
            word_input_ids
        )

        _, word_hidden = self.word_gru(
            word_embedded
        )

        # Take final hidden state
        word_hidden = word_hidden[-1]


        # --------------------------------------------------
        # CHARACTER BRANCH
        # --------------------------------------------------

        char_embedded = self.char_embedding(
            char_input_ids
        )

        _, char_hidden = self.char_gru(
            char_embedded
        )

        # Take final hidden state
        char_hidden = char_hidden[-1]


        # --------------------------------------------------
        # COMBINE WORD + CHARACTER FEATURES
        # --------------------------------------------------

        combined = torch.cat(
            [
                word_hidden,
                char_hidden
            ],
            dim=1
        )


        # --------------------------------------------------
        # DROPOUT
        # --------------------------------------------------

        combined = self.dropout(
            combined
        )


        # --------------------------------------------------
        # CLASSIFICATION
        # --------------------------------------------------

        output = self.fc(
            combined
        )


        return output


# --------------------------------------------------
# TEST MODEL
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("HYBRID WORD + CHARACTER GRU MODEL")
    print("=" * 60)


    # Example vocabulary sizes
    WORD_VOCAB_SIZE = 2207
    CHAR_VOCAB_SIZE = 79


    # Create model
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


    print("\nModel:")
    print(model)


    # --------------------------------------------------
    # TEST INPUTS
    # --------------------------------------------------

    batch_size = 32

    word_sequence_length = 30
    char_sequence_length = 152


    word_input = torch.randint(
        0,
        WORD_VOCAB_SIZE,
        (
            batch_size,
            word_sequence_length
        )
    )


    char_input = torch.randint(
        0,
        CHAR_VOCAB_SIZE,
        (
            batch_size,
            char_sequence_length
        )
    )


    # --------------------------------------------------
    # FORWARD PASS
    # --------------------------------------------------

    output = model(
        word_input,
        char_input
    )


    print("\nWord input shape:")
    print(word_input.shape)


    print("\nCharacter input shape:")
    print(char_input.shape)


    print("\nOutput shape:")
    print(output.shape)


    print("\nExpected output:")
    print("(batch_size, 3)")