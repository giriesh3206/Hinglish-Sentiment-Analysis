from pathlib import Path

# Path to the dataset
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "IIITH_Codemixed.txt"

# Read the dataset
with open(DATA_PATH, "r", encoding="utf-8") as file:
    lines = file.readlines()

print("Total lines:", len(lines))

print("\nFirst 10 lines:\n")

for i, line in enumerate(lines[:10], start=1):
    print(f"{i}: {line.rstrip()}")