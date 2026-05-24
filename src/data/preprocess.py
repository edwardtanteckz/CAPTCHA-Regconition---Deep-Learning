"""
NOTE: Replicates Step 4: Create the character vocabulary
Character vocabulary for CAPTCHA recognition.

Builds a mapping between characters and integers, required for encoding
labels as sequences of numbers for model training (especially CTC loss).

Usage:
    from src.data.preprocess import Vocabulary

    vocab = Vocabulary.from_csv("data/raw/train/train.csv")
    encoded = vocab.encode("KTQe")   # [5, 23, 20, 8]
    decoded = vocab.decode([5, 23, 20, 8])  # "KTQe"
"""

# NOTE: commented out code is tensorflow implementation of Step 4
# # =============================================================================
# # Step 4: Create the character vocabulary
# # ===========================================================================
# # A model can't read 'A', 'B', 'C'. It requires numbers.
# # Here, we create a mapping from each character to a special number.
# print("
# --> Step 4: Creating character vocabulary.")

# # Get all the unique characters in the training text
# all_text = "".join(train_ds["text"])
# characters = sorted(list(set(all_text)))

# # The StringLookup layer does the heavy lifting of creating the mapping.
# char_to_num = layers.StringLookup(vocabulary=list(characters), mask_token=None)
# num_to_char = layers.StringLookup(vocabulary=char_to_num.get_vocabulary(), mask_token=None, invert=True)

# print(f"   - Vocabulary size: {char_to_num.vocabulary_size()}")

# print(f"   - Vocabulary: {''.join(char_to_num.get_vocabulary())}")

import csv
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent.parent / "data" / "raw" / "train"


class Vocabulary:
    BLANK = "<BLANK>"  # reserved token for CTC blank

    def __init__(self, characters: list[str]):
        # Index 0 is reserved for the CTC blank token
        self.chars = [self.BLANK] + sorted(characters)
        self.char_to_idx = {c: i for i, c in enumerate(self.chars)}
        self.idx_to_char = {i: c for i, c in enumerate(self.chars)}

    def __len__(self) -> int:
        return len(self.chars)

    @property
    def blank_idx(self) -> int:
        return 0

    def encode(self, text: str) -> list[int]:
        return [self.char_to_idx[c] for c in text]

    def decode(self, indices: list[int], remove_blank: bool = True) -> str:
        chars = [self.idx_to_char[i] for i in indices]
        if remove_blank:
            chars = [c for c in chars if c != self.BLANK]
        return "".join(chars)

    @classmethod
    def from_csv(cls, csv_path: Path) -> "Vocabulary":
        print(f"Building vocabulary from {csv_path} ...")
        all_chars = set()
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                all_chars.update(row["text"])
        vocab = cls(list(all_chars))
        print(f"  Vocabulary size : {len(vocab)} (including blank token)")
        print(f"  Characters      : {''.join(sorted(all_chars))}")
        return vocab


if __name__ == "__main__":
    vocab = Vocabulary.from_csv(DATA_DIR / "train.csv")

    test_label = "KTQe"
    encoded = vocab.encode(test_label)
    decoded = vocab.decode(encoded)
    print(f"\nEncode '{test_label}' -> {encoded}")
    print(f"Decode {encoded} -> '{decoded}'")
