from pathlib import Path
from preprocessing import preprocess_text
import pandas as pd


# Path to the raw dataset
DATA_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "IIITH_Codemixed.txt"
)


def load_dataset():
    rows = []

    # Open the raw dataset
    with open(DATA_PATH, "r", encoding="utf-8") as file:

        for line in file:

            # Remove newline and unnecessary spaces
            line = line.strip()

            # Skip empty lines
            if not line:
                continue

            # Split the line using tab
            parts = line.split("\t")

            # Dataset format:
            # ID | TEXT | LABEL | LABEL
            if len(parts) >= 4:

                sample_id = parts[0]
                text = parts[1]
                label = parts[-1]

                rows.append({
                    "id": sample_id,
                    "text": text,
                    "label": int(label)
                })

    # Convert list of dictionaries into DataFrame
    return pd.DataFrame(rows)


if __name__ == "__main__":

    # --------------------------------------------------
    # 1. LOAD RAW DATASET
    # --------------------------------------------------

    df = load_dataset()

    print("=" * 60)
    print("RAW DATASET LOADED")
    print("=" * 60)

    print("Dataset shape:", df.shape)


    # --------------------------------------------------
    # 2. APPLY PREPROCESSING
    # --------------------------------------------------

    df["text"] = df["text"].apply(preprocess_text)


    # --------------------------------------------------
    # 3. DISPLAY FIRST 10 ROWS
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("FIRST 10 PROCESSED ROWS")
    print("=" * 60)

    print(
        df.head(10).to_string(index=False)
    )


    # --------------------------------------------------
    # 4. DISPLAY LABEL DISTRIBUTION
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("LABEL DISTRIBUTION")
    print("=" * 60)

    print(
        df["label"].value_counts().sort_index()
    )


    # --------------------------------------------------
    # 5. SAVE PROCESSED DATASET
    # --------------------------------------------------

    processed_path = (
        DATA_PATH.parent / "processed_dataset.csv"
    )

    df.to_csv(
        processed_path,
        index=False
    )

    print("\n" + "=" * 60)
    print("PROCESSED DATASET SAVED")
    print("=" * 60)

    print(f"Location: {processed_path}")