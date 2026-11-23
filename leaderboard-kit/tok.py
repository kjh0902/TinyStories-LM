"""Tokenizers the leaderboard can run without your code: tokenizer.json in one of four types.

  {"type": "a3-bpe", "vocab": {"0": "00", ...}, "merges": [[a, b], ...]}   your A3 BPE tokenizer
  {"type": "bytes"}                                                      UTF-8 bytes, 256 ids
  {"type": "chars", "chars": ["\\n", " ", "a", ...]}                      one id per character
  {"type": "hf", "json": {...}}                                          a Hugging Face `tokenizers` file

Whatever the type, decode(encode(text)) must give back exactly the text it was given.
"""
import json


class A3BPE:
    """Same rules as the A3 Tokenizer: split on whitespace, a space before every word but the
    first, then apply the merges in the order they were learned."""
    def __init__(self, vocab, merges):
        self.vocab = {int(k): bytes.fromhex(v) for k, v in vocab.items()}
        self.ranks = {tuple(p): i for i, p in enumerate(merges)}
        self.pair_to_id = {tuple(p): 256 + i for i, p in enumerate(merges)}
        self.vocab_size = max(self.vocab) + 1
        self._cache = {}

    def _word(self, b):
        if b in self._cache:
            return self._cache[b]
        ids = list(b)
        while len(ids) > 1:
            best = None
            for i in range(len(ids) - 1):
                r = self.ranks.get((ids[i], ids[i + 1]))
                if r is not None and (best is None or r < best[0]):
                    best = (r, i)
            if best is None:
                break
            i = best[1]
            ids[i:i + 2] = [self.pair_to_id[(ids[i], ids[i + 1])]]
        self._cache[b] = ids
        return ids

    def encode(self, text):
        out = []
        for i, w in enumerate(text.split()):
            out.extend(self._word(((" " + w) if i else w).encode("utf-8")))
        return out

    def token_bytes(self, i):
        return len(self.vocab[i])

    def decode(self, ids):
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")


class Bytes:
    vocab_size = 256
    def encode(self, text): return list(text.encode("utf-8"))
    def decode(self, ids): return bytes(ids).decode("utf-8", errors="replace")
    def token_bytes(self, i): return 1


class Chars:
    def __init__(self, chars):
        self.chars = list(chars)
        self.index = {c: i for i, c in enumerate(self.chars)}
        self.vocab_size = len(self.chars)
    def encode(self, text):
        missing = sorted(set(text) - set(self.index))
        if missing:
            raise ValueError(f"characters not in the tokenizer: {missing[:10]}")
        return [self.index[c] for c in text]
    def decode(self, ids): return "".join(self.chars[i] for i in ids)
    def token_bytes(self, i): return len(self.chars[i].encode("utf-8"))


class HF:
    def __init__(self, spec):
        from tokenizers import Tokenizer
        self.t = Tokenizer.from_str(json.dumps(spec))
        self.vocab_size = self.t.get_vocab_size(with_added_tokens=True)
    def encode(self, text): return self.t.encode(text, add_special_tokens=False).ids
    def decode(self, ids): return self.t.decode(ids, skip_special_tokens=False)
    def token_bytes(self, i): return max(1, len(self.t.decode([i]).encode("utf-8")))


def load(path):
    d = json.load(open(path, encoding="utf-8"))
    kind = d.get("type")
    if kind == "a3-bpe":
        return A3BPE(d["vocab"], d["merges"])
    if kind == "bytes":
        return Bytes()
    if kind == "chars":
        return Chars(d["chars"])
    if kind == "hf":
        return HF(d["json"])
    raise ValueError(f"tokenizer.json: unknown type {kind!r} (a3-bpe, bytes, chars or hf)")
