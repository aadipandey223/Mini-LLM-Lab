"""Pure Python Byte-Pair Encoding (BPE) Tokenizer for Python Functions & Docstrings.
Zero external dependencies — implements byte-level BPE training, encoding, and decoding.
"""
from collections import Counter
import json
from pathlib import Path


SPECIAL_TOKENS = {
    "<|pad|>": 0,
    "<|bos|>": 1,
    "<|eos|>": 2,
    "<|docstring|>": 3,
    "<|code|>": 4,
}


class BytePairTokenizer:
    def __init__(self) -> None:
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {}
        self.special_tokens = dict(SPECIAL_TOKENS)
        self._init_base_vocab()

    def _init_base_vocab(self) -> None:
        offset = len(self.special_tokens)
        self.vocab = {idx: tok.encode("utf-8") for tok, idx in self.special_tokens.items()}
        for b in range(256):
            self.vocab[offset + b] = bytes([b])

    @staticmethod
    def _get_pair_stats(ids: list[int]) -> Counter[tuple[int, int]]:
        return Counter(zip(ids, ids[1:]))

    @staticmethod
    def _merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
        merged: list[int] = []
        i = 0
        n = len(ids)
        while i < n:
            if i < n - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                merged.append(new_id)
                i += 2
            else:
                merged.append(ids[i])
                i += 1
        return merged

    def train(self, corpus: str, target_vocab_size: int = 8192) -> None:
        offset = len(self.special_tokens)
        ids = [offset + b for b in corpus.encode("utf-8")]
        num_merges = target_vocab_size - (offset + 256)

        for step in range(num_merges):
            stats = self._get_pair_stats(ids)
            if not stats:
                break
            best_pair, freq = stats.most_common(1)[0]
            if freq < 2:
                break
            new_id = offset + 256 + step
            ids = self._merge_pair(ids, best_pair, new_id)
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        offset = len(self.special_tokens)
        ids = [offset + b for b in text.encode("utf-8")]
        while len(ids) >= 2:
            stats = self._get_pair_stats(ids)
            best_pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if best_pair not in self.merges:
                break
            ids = self._merge_pair(ids, best_pair, self.merges[best_pair])
        if add_bos:
            ids = [self.special_tokens["<|bos|>"]] + ids
        if add_eos:
            ids = ids + [self.special_tokens["<|eos|>"]]
        return ids

    def decode(self, ids: list[int]) -> str:
        raw = b"".join(self.vocab[i] for i in ids if i not in self.special_tokens.values())
        return raw.decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        payload = {
            "merges": [[a, b, new_id] for (a, b), new_id in self.merges.items()],
            "special_tokens": self.special_tokens,
        }
        Path(path).write_text(json.dumps(payload), encoding="utf-8")
