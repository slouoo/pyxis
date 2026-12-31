from __future__ import annotations

import gzip
import json
import re
from collections import Counter
from itertools import islice
from pathlib import Path
from typing import Iterator, Sequence

SMILES_REGEX = re.compile(
    r"(\[[^\]]+\]|Br?|Cl?|Si|Se|se|As|Te|te|B|C|N|O|P|S|F|I|b|c|n|o|p|s|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"
)
SPECIAL = {"[PAD]": 0, "[BOS]": 1, "[EOS]": 2, "[UNK]": 3}


def identities(path: Path, limit: int | None = None) -> Iterator[str]:
    with gzip.open(path, "rt", encoding="utf8") as stream:
        for line in islice(stream, limit):
            yield json.loads(line)["identity"]


class SmilesTokenizer:
    def __init__(self, vocab: dict[str, int] | None = None):
        self.vocab = dict(SPECIAL if vocab is None else vocab)
        if not SPECIAL.items() <= self.vocab.items() or sorted(
            self.vocab.values()
        ) != list(range(len(self.vocab))):
            raise ValueError("Invalid vocabulary IDs")
        self.tokens = sorted(self.vocab, key=self.vocab.__getitem__)
        self.unparsed: Counter[str] = Counter()

    def __len__(self) -> int:
        return len(self.tokens)

    def tokenize(self, smiles: str) -> list[str]:
        tokens = SMILES_REGEX.findall(smiles)
        if "".join(tokens) != smiles:
            end = 0
            for match in SMILES_REGEX.finditer(smiles):
                self.unparsed.update(smiles[end : match.start()])
                end = match.end()
            self.unparsed.update(smiles[end:])
            raise ValueError(f"Unparsed characters in {smiles!r}")
        if any(t in SPECIAL for t in tokens):
            raise ValueError("Reserved token in SMILES")
        return tokens

    def encode(
        self, smiles: str, add_bos: bool = True, add_eos: bool = True
    ) -> list[int]:
        ids = [self.vocab.get(t, 3) for t in self.tokenize(smiles)]
        return [1] * add_bos + ids + [2] * add_eos

    def decode(self, token_ids: Sequence[int], strip_special: bool = True) -> str:
        return "".join(
            self.tokens[i] if 0 <= i < len(self) else "[UNK]"
            for i in token_ids
            if not strip_special or i >= 4
        )

    @classmethod
    def build_from_mothers_gz(
        cls, train_mothers_gz: Path, min_freq: int = 1, *, limit: int | None = None
    ) -> SmilesTokenizer:
        tokenizer = cls()
        counts: Counter[str] = Counter()
        for smiles in identities(train_mothers_gz, limit):
            counts.update(tokenizer.tokenize(smiles))
        vocab = SPECIAL.copy()
        for token in sorted(counts, key=lambda t: (-counts[t], t)):
            if counts[token] >= min_freq:
                vocab[token] = len(vocab)
        return cls(vocab)

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.vocab, indent=2), encoding="utf8")

    @classmethod
    def load(cls, path: Path) -> SmilesTokenizer:
        return cls(json.loads(Path(path).read_text(encoding="utf8")))
