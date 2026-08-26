import re


def preprocess_text(text):
    """
    Basic preprocessing for Hinglish text.

    We preserve the actual words and sentiment-bearing content
    while normalizing common formatting noise.
    """

    # 1. Convert text to lowercase
    text = text.lower()

    # 2. Replace URLs with a special token
    text = re.sub(r"https?://\S+|www\.\S+", " <URL> ", text)

    # 3. Normalize repeated whitespace
    text = re.sub(r"\s+", " ", text)

    # 4. Remove leading/trailing spaces
    text = text.strip()

    return text


if __name__ == "__main__":

    examples = [
        "Ye MODI Ji ka mehnat ka rang hi... Great MODi ji!!!",
        "salmaaaan........bhaijaaaaannnn...",
        "mzaaa aa gya",
        "I don't know bt I want to ask...",
        "hello     bhai https://example.com"
    ]

    for text in examples:
        print("BEFORE :", text)
        print("AFTER  :", preprocess_text(text))
        print("-" * 60)