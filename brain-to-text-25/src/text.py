import re
from typing import Dict, List, Tuple


DEFAULT_VOCAB = "abcdefghijklmnopqrstuvwxyz '"


def build_vocab(vocab: str = DEFAULT_VOCAB) -> Tuple[Dict[str, int], Dict[int, str]]:
    # CTC uses blank id 0; shift others by +1
    stoi = {ch: i + 1 for i, ch in enumerate(vocab)}
    itos = {i + 1: ch for i, ch in enumerate(vocab)}
    itos[0] = ""  # blank maps to empty
    return stoi, itos


_punct_re = re.compile(r"[\.,;:!?()\[\]{}\"“”’‘—–-]")


def normalize_text(s: str, lowercase: bool = True, remove_punct: bool = True) -> str:
    if s is None:
        return ""
    if lowercase:
        s = s.lower()
    if remove_punct:
        s = _punct_re.sub("", s)
    s = " ".join(s.split())
    return s


def text_to_indices(s: str, stoi: Dict[str, int]) -> List[int]:
    return [stoi[ch] for ch in s if ch in stoi]


def ctc_collapse(indices: List[int]) -> List[int]:
    # collapse repeats and remove blanks (0)
    out = []
    prev = None
    for idx in indices:
        if idx != 0 and idx != prev:
            out.append(idx)
        prev = idx
    return out


def indices_to_text(idxs: List[int], itos: Dict[int, str]) -> str:
    return "".join(itos.get(i, "") for i in idxs)


class CharTokenizer:
    """A simple character-level tokenizer for CTC."""

    def __init__(self, vocab: str):
        self.vocab = vocab
        self.stoi, self.itos = build_vocab(vocab)
        self.blank_id = 0

    def encode(self, text: str) -> List[int]:
        """Converts a string to a list of token indices."""
        normalized_text = normalize_text(text)
        return text_to_indices(normalized_text, self.stoi)

    def decode(self, indices: List[int], collapse: bool = True) -> str:
        """Converts a list of token indices to a string."""
        if collapse:
            indices = ctc_collapse(indices)
        return indices_to_text(indices, self.itos)

    def __len__(self):
        return len(self.stoi) + 1 # +1 for the blank token
