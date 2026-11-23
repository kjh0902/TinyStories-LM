from contextlib import ExitStack
import hashlib
import json
import random
import shutil
import time

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from .common import Progress, dump, fingerprint, kit, path, sha256


def text_batches(cfg):
    for batch in pq.ParquetFile(path(cfg["data"]["train"])).iter_batches(batch_size=cfg["data"]["batch_size"], columns=["text"], use_threads=False):
        yield batch.column(0).to_pylist()


def train_tokenizer(cfg, force=False):
    out = path(cfg["data"]["tokenizer_dir"])
    source = path(cfg["data"]["train"])
    spec = {"source_sha256": sha256(source), "settings": cfg["tokenizer"], "bytelevel_regex": True,
            "add_prefix_space": False, "normalizer": None, "special_tokens": [], "joined_spacing": True}
    if (out / "manifest.json").exists() and not force:
        saved = json.loads((out / "manifest.json").read_text())
        if saved["fingerprint"] != fingerprint(spec) or sha256(out / "tokenizer.json") != saved["tokenizer_sha256"]:
            raise ValueError("Tokenizer 입력/설정이 다릅니다. --force로 다시 생성하세요.")
        print("Tokenizer cache verified; reuse", out, flush=True)
        return saved
    stage = out.with_name(out.name + ".building")
    stage.mkdir(parents=True, exist_ok=True)
    n = pq.ParquetFile(source).metadata.num_rows
    progress = Progress("tokenizer_input", n)
    def iterator():
        done = 0
        for texts in text_batches(cfg):
            batch = [("" if done + i == 0 else " ") + t for i, t in enumerate(texts)]
            done += len(texts)
            progress.update(done)
            yield batch
        progress.update(done, force=True)
    started = time.monotonic()
    tokenizer = Tokenizer(models.BPE(unk_token=None, dropout=None))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=cfg["tokenizer"]["vocab_size"], min_frequency=cfg["tokenizer"]["min_frequency"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=[], show_progress=True)
    tokenizer.train_from_iterator(iterator(), trainer=trainer, length=n)
    assert tokenizer.get_vocab_size() == cfg["model"]["vocab_size"] == 8192
    assert set(pre_tokenizers.ByteLevel.alphabet()).issubset(tokenizer.get_vocab())
    assert not json.loads(tokenizer.to_str())["added_tokens"]
    for text in [" Café E\u0301LISE\n\t안녕 😀 ", "<|endoftext|>", "'s toy", "Hello  world!"]:
        assert tokenizer.decode(tokenizer.encode(text).ids, skip_special_tokens=False) == text
    tokenizer.save(str(stage / "tokenizer.json"))
    manifest = {**spec, "fingerprint": fingerprint(spec), "stories": n,
                "tokenizer_sha256": sha256(stage / "tokenizer.json"), "seconds": time.monotonic() - started}
    dump(stage / "manifest.json", manifest)
    if out.exists():
        shutil.rmtree(out)
    stage.rename(out)
    print(json.dumps(manifest), flush=True)
    return manifest


def build_cache(cfg, force=False):
    train_tokenizer(cfg)
    td = path(cfg["data"]["tokenizer_dir"])
    out = path(cfg["data"]["cache_dir"])
    spec = {"source_sha256": sha256(path(cfg["data"]["train"])), "tokenizer_sha256": sha256(td / "tokenizer.json"), "format": 1}
    if (out / "manifest.json").exists() and not force:
        saved = json.loads((out / "manifest.json").read_text())
        if saved["fingerprint"] != fingerprint(spec):
            raise ValueError("Token cache 입력이 다릅니다. --force로 다시 생성하세요.")
        for name, digest in saved["files_sha256"].items():
            assert sha256(out / name) == digest, name
        print("Token cache verified; reuse", out, flush=True)
        return saved
    stage = out.with_name(out.name + ".building")
    stage.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(td / "tokenizer.json"))
    score, _ = kit()
    n = pq.ParquetFile(path(cfg["data"]["train"])).metadata.num_rows
    offsets = np.lib.format.open_memmap(stage / "offsets.npy", mode="w+", dtype="<u8", shape=(n + 1,))
    prefix_offsets = np.lib.format.open_memmap(stage / "plain_prefix_offsets.npy", mode="w+", dtype="<u8", shape=(n + 1,))
    drops = np.lib.format.open_memmap(stage / "spaced_prefix_drop.npy", mode="w+", dtype="<u4", shape=(n,))
    progress = Progress("cache_and_roundtrip", n)
    started = time.monotonic()
    i = ntokens = nprefix = words = nbytes = boundary_checks = 0
    offsets[0] = prefix_offsets[0] = 0
    previous = None
    rng = random.Random(42)
    probes = []
    with ExitStack() as stack:
        token_file = stack.enter_context((stage / "tokens.u16").open("wb"))
        prefix_file = stack.enter_context((stage / "plain_prefix.u16").open("wb"))
        for texts in text_batches(cfg):
            assert all(t and score.normalize(t) == t for t in texts)
            plain = tokenizer.encode_batch(texts, add_special_tokens=False)
            spaced = tokenizer.encode_batch([" " + t for t in texts], add_special_tokens=False)
            ids_plain = [e.ids for e in plain]
            ids_spaced = [e.ids for e in spaced]
            assert tokenizer.decode_batch(ids_plain, skip_special_tokens=False) == texts
            assert tokenizer.decode_batch(ids_spaced, skip_special_tokens=False) == [" " + t for t in texts]
            # Overlapping groups cover every original adjacent story boundary.
            joined_groups, expected_groups = [], []
            for start in range(0, len(texts), 128):
                group = texts[start:start + 128]
                expected = []
                if start == 0 and previous is not None:
                    group = [previous[0]] + group
                    expected.extend(previous[1])
                    for ids in ids_spaced[start:start + 128]: expected.extend(ids)
                else:
                    expected.extend(ids_plain[start])
                    for ids in ids_spaced[start + 1:start + 128]: expected.extend(ids)
                    if start:
                        group = [texts[start - 1]] + group
                        expected = ids_plain[start - 1] + [x for ids in ids_spaced[start:start + 128] for x in ids]
                joined_groups.append(" ".join(group))
                expected_groups.append(expected)
                boundary_checks += len(group) - 1
            assert [e.ids for e in tokenizer.encode_batch(joined_groups, add_special_tokens=False)] == expected_groups
            previous = (texts[-1], ids_plain[-1])
            for text, a, b in zip(texts, ids_plain, ids_spaced):
                overlap = min(len(a), len(b))
                cut = 0
                while cut < overlap and a[len(a) - overlap + cut:] != b[len(b) - overlap + cut:]:
                    cut += 1
                common = overlap - cut
                prefix = a[:len(a) - common] if common else a
                drops[i] = len(b) - common
                token_file.write(np.asarray(b, dtype="<u2").tobytes())
                prefix_file.write(np.asarray(prefix, dtype="<u2").tobytes())
                ntokens += len(b); nprefix += len(prefix); i += 1
                offsets[i] = ntokens; prefix_offsets[i] = nprefix
                words += len(text.split()); nbytes += len(text.encode("utf-8"))
                if len(probes) < 256: probes.append(text)
                elif rng.randrange(i) < 256: probes[rng.randrange(256)] = text
            progress.update(i, tokens=ntokens)
    assert i == n and boundary_checks >= n - 1
    adversarial = ["'s toy", "“Café!”", "😀!", "---", "E\u0301LISE", "'re", "42", ".", "안녕"]
    for _ in range(128):
        group = rng.sample(probes, 8) + rng.sample(adversarial, 3)
        rng.shuffle(group)
        cached = tokenizer.encode(group[0]).ids + [x for text in group[1:] for x in tokenizer.encode(" " + text).ids]
        assert cached == tokenizer.encode(" ".join(group)).ids
    offsets.flush(); prefix_offsets.flush(); drops.flush()
    first_delta = int(prefix_offsets[1] - prefix_offsets[0]) - int(drops[0])
    files = ["tokens.u16", "plain_prefix.u16", "offsets.npy", "plain_prefix_offsets.npy", "spaced_prefix_drop.npy"]
    manifest = {**spec, "fingerprint": fingerprint(spec), "stories": n, "spaced_tokens": ntokens,
                "canonical_tokens": ntokens + first_delta, "prefix_tokens": nprefix, "words": words, "body_bytes": nbytes,
                "all_story_roundtrips": True, "adjacent_boundary_checks": boundary_checks,
                "random_boundary_tests": 128, "files_sha256": {name: sha256(stage / name) for name in files},
                "seconds": time.monotonic() - started}
    dump(stage / "manifest.json", manifest)
    if out.exists(): shutil.rmtree(out)
    stage.rename(out)
    progress.update(n, force=True, tokens=ntokens)
    print(json.dumps(manifest), flush=True)
    return manifest
