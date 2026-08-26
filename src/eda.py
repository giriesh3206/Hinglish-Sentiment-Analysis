from data_loader import load_dataset


# Load dataset
df = load_dataset()

print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)

print("Number of samples:", len(df))
print("Number of columns:", len(df.columns))

print("\nColumns:")
print(df.columns.tolist())


# Missing values
print("\n" + "=" * 60)
print("MISSING VALUES")
print("=" * 60)

print(df.isnull().sum())


# Duplicate texts
print("\n" + "=" * 60)
print("DUPLICATES")
print("=" * 60)

print("Duplicate rows:", df.duplicated().sum())
print("Duplicate texts:", df["text"].duplicated().sum())


# Label distribution
print("\n" + "=" * 60)
print("SENTIMENT DISTRIBUTION")
print("=" * 60)

label_counts = df["label"].value_counts().sort_index()

label_names = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}

for label, count in label_counts.items():
    percentage = count / len(df) * 100
    print(f"{label} - {label_names[label]}: {count} ({percentage:.2f}%)")


# Word count
df["word_count"] = df["text"].str.split().str.len()

print("\n" + "=" * 60)
print("TEXT LENGTH")
print("=" * 60)

print(df["word_count"].describe())


# Shortest sentences
print("\n" + "=" * 60)
print("SHORTEST EXAMPLES")
print("=" * 60)

print(
    df.sort_values("word_count")[["text", "label", "word_count"]]
    .head(10)
    .to_string(index=False)
)


# Longest sentences
print("\n" + "=" * 60)
print("LONGEST EXAMPLES")
print("=" * 60)

print(
    df.sort_values("word_count", ascending=False)[
        ["text", "label", "word_count"]
    ]
    .head(10)
    .to_string(index=False)
)


# Examples by sentiment
for label, name in label_names.items():

    print("\n" + "=" * 60)
    print(f"{name.upper()} EXAMPLES")
    print("=" * 60)

    examples = df[df["label"] == label]["text"].head(5)

    for i, text in enumerate(examples, start=1):
        print(f"{i}. {text}")