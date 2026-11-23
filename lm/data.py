import json
import math

import numpy as np

from .common import path, sha256


class TokenCache:
    def __init__(self, cfg):
        self.directory = path(cfg["data"]["cache_dir"])
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        assert self.manifest["source_sha256"] == sha256(path(cfg["data"]["train"])), "학습 데이터가 변경됐습니다."
        td = path(cfg["data"]["tokenizer_dir"])
        assert self.manifest["tokenizer_sha256"] == sha256(td / "tokenizer.json"), "Tokenizer가 변경됐습니다."
        tokenizer_manifest = json.loads((td / "manifest.json").read_text())
        assert tokenizer_manifest["settings"] == cfg["tokenizer"], "Tokenizer 설정이 변경됐습니다."
        self.tokens = np.memmap(self.directory / "tokens.u16", mode="r", dtype="<u2")
        pfile = self.directory / "plain_prefix.u16"
        self.prefix = np.memmap(pfile, mode="r", dtype="<u2") if pfile.stat().st_size else np.empty(0, dtype="<u2")
        self.offsets = np.load(self.directory / "offsets.npy", mmap_mode="r")
        self.prefix_offsets = np.load(self.directory / "plain_prefix_offsets.npy", mmap_mode="r")
        self.drops = np.load(self.directory / "spaced_prefix_drop.npy", mmap_mode="r")
        self.lengths = np.diff(self.offsets)
        self.delta = np.diff(self.prefix_offsets).astype(np.int64) - self.drops
        self.n = len(self.lengths)
        assert self.n == self.manifest["stories"]
        assert int(self.offsets[-1]) == len(self.tokens) == self.manifest["spaced_tokens"]
        assert int(self.prefix_offsets[-1]) == len(self.prefix)
        self.seed = cfg["training"]["seed"]
        self.context = cfg["model"]["context"]
        self.budget = self.context * cfg["training"]["micro_batch"] * cfg["training"]["accumulation"]

    def story(self, index, plain=False):
        a, b = int(self.offsets[index]), int(self.offsets[index + 1])
        body = self.tokens[a:b]
        if not plain:
            return body
        p, q = int(self.prefix_offsets[index]), int(self.prefix_offsets[index + 1])
        return np.concatenate((self.prefix[p:q], body[int(self.drops[index]):]))

    def epoch(self, epoch):
        return EpochStream(self, epoch)

    def plan(self, epochs):
        result = []
        for e in range(epochs):
            first = int(np.random.default_rng(self.seed + e).permutation(self.n)[0])
            tokens = int(self.manifest["spaced_tokens"]) + int(self.delta[first])
            result.append({"epoch": e, "first_story": first, "tokens": tokens, "targets": tokens - 1,
                           "steps": math.ceil((tokens - 1) / self.budget)})
        return result


class EpochStream:
    def __init__(self, cache, epoch):
        self.cache = cache
        self.order = np.random.default_rng(cache.seed + epoch).permutation(cache.n).astype(np.uint32)
        self.cumulative = np.empty(cache.n + 1, dtype=np.uint64)
        self.cumulative[0] = 0
        np.cumsum(cache.lengths[self.order], out=self.cumulative[1:])
        delta = int(cache.delta[int(self.order[0])])
        if delta >= 0: self.cumulative[1:] += delta
        else: self.cumulative[1:] -= -delta
        self.tokens = int(self.cumulative[-1])
        self.first = cache.story(int(self.order[0]), plain=True)

    def span(self, start, length):
        assert 0 <= start and start + length <= self.tokens
        out = np.empty(length, dtype=np.uint16)
        position = int(np.searchsorted(self.cumulative, start, side="right") - 1)
        written = 0
        while written < length:
            story = self.first if position == 0 else self.cache.story(int(self.order[position]))
            offset = start + written - int(self.cumulative[position])
            count = min(len(story) - offset, length - written)
            out[written:written + count] = story[offset:offset + count]
            written += count
            position += 1
        return out

    def step_batches(self, target_offset, micro_batch, budget=None):
        count = min(budget or self.cache.budget, self.tokens - 1 - target_offset)
        assert count > 0
        sequence = self.span(target_offset, count + 1)
        context = self.cache.context
        full, tail = divmod(count, context)
        batches = []
        for first in range(0, full, micro_batch):
            starts = [i * context for i in range(first, min(first + micro_batch, full))]
            x = np.stack([sequence[s:s + context] for s in starts]).astype(np.int64)
            y = np.stack([sequence[s + 1:s + context + 1] for s in starts]).astype(np.int64)
            batches.append((x, y))
        if tail:
            s = full * context
            batches.append((sequence[None, s:s + tail].astype(np.int64), sequence[None, s + 1:s + tail + 1].astype(np.int64)))
        return count, batches
