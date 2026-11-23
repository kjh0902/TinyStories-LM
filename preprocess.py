import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import resource
import struct
import time

import ijson
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset"

NAMES = ["Children-Stories-Collection", "SimpleStories", "Stories-by-Complexity",
         "Synthetic-Childrens-Stories", "TinyStoriesV2-GPT4"]

EOT = "<|endoftext|>"

def files_for(name):
    base = DATA / name
    if name == NAMES[0]: return sorted(base.glob("*.json"))
    if name == NAMES[1]: return sorted(base.glob("*.parquet"))
    if name == NAMES[2]: return [base / "data/train/train.json"]
    if name == NAMES[3]: return sorted(base.glob("*.jsonl"))
    return sorted(base.glob("*.txt"))

def iter_rows(path, trailers=None):
    """Return (physical record/segment number, text, optional metadata)."""
    if path.suffix == ".parquet":
        k = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2048):
            for row in batch.to_pylist():
                k += 1
                yield k, row.get("story"), row
    elif path.suffix == ".json":
        with path.open("rb") as f:
            for k, row in enumerate(ijson.items(f, "item"), 1):
                yield k, row.get("text") if isinstance(row, dict) else None, row
    elif path.suffix == ".jsonl":
        with path.open(encoding="utf-8", errors="strict") as f:
            for k, line in enumerate(f, 1):
                try: row = json.loads(line)
                except json.JSONDecodeError:
                    yield k, None, {"parse_error": True}
                    continue
                yield k, row.get("text") if isinstance(row, dict) else None, row
    else:
        # Exact raw body is the literal segment between delimiters, including LF.
        buffer = ""
        k = 0
        with path.open(encoding="utf-8", errors="strict", newline="") as f:
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk: break
                parts = (buffer + chunk).split(EOT)
                buffer = parts.pop()
                for text in parts:
                    k += 1
                    yield k, text, {}
        if buffer.strip():
            yield k + 1, buffer, {"unterminated_final_segment": True}
        elif trailers is not None:
            trailers[str(path.relative_to(DATA))] = {"bytes": len(buffer.encode()), "excluded_terminal_whitespace": True}

OUTPUT = ROOT / "processed"
PRACTICE = ROOT / "leaderboard-kit/practice.txt"
SCORE = ROOT / "leaderboard-kit/score.py"
ROLE_TOKEN = re.compile(r"<\|[^\s<>]+\|>|\[/?INST\]|<</?SYS>>|(?:^|\n)\s*</?s>\s*(?=\n|$)")
ROLE_LABEL = re.compile(r"(?:^|\n)\s*(user|human|assistant|system|prompt|instruction|response)\s*:", re.I)
SYSTEM_TEXT = re.compile(r"^\s*(?:you are (?:chatgpt|a helpful assistant|an ai (?:assistant|language model))\b|as an ai language model\b)", re.I)
PREAMBLE = re.compile(r"^\s*(?:sure[!,.:\s]+|certainly[!,.:\s]+)(?:here(?:'s| is| are))\s+.{0,100}\b(?:story|stories)\b", re.I)
META_START = re.compile(r"^\s*here(?:'s| is| are)\s+.{0,100}\b(?:story|stories)\b", re.I)
META_CONTEXT = re.compile(r"\b(?:your (?:request|guidelines|prompt|text|excel|requirements)|you (?:provided|requested)|as requested|following your|as you requested)\b", re.I)
REFUSAL = re.compile(r"^\s*(?:(?:i'm|i am) sorry[,!.\s]*)?i (?:cannot|can't|am unable to) (?:write|generate|create|provide|fulfill|comply|assist|help)\b", re.I)
REFUSAL_CONTEXT = re.compile(r"\b(?:your request|this request|this story|the story|safety concerns|policy|guidelines|inappropriate|as an ai)\b", re.I)
CLARIFICATION = re.compile(r"^\s*i can't see what you want me to write\b", re.I)
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufffd]")
LONG_WORD = re.compile(r"[A-Za-z]{80,}")
LONG_SPACE_TOKEN = re.compile(r"\S{100,}")
ASCII_LETTER = re.compile(r"[A-Za-z]")
NONLATIN = re.compile(r"[\u0370-\u052f\u0530-\u1cff\u2c00-\u2dff\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
ENGLISH = re.compile(r"\b(?:the|and|was|were|said|with|his|her|they|their|she|he|had|would|could|little|there|that|this)\b", re.I | re.ASCII)
REPEAT = re.compile(r"(?<!\S)(\S+(?: \S+){0,5})(?: \1){7,}(?!\S)")
SYMBOL_REPEAT = re.compile(r"(?<!\S)([*#=_~])(?: \1){39,}(?!\S)")
INTRO_ONLY = re.compile(r"^(?:once(?: upon(?: a(?: time)?)?)?|one day[, ]+(?:there (?:was|lived) )?(?:a|an|the) (?:[\w-]+ ){0,6}(?:boy|girl|cat|dog|fish|bird|bear|rabbit) (?:named|called) [A-Za-z]+)$", re.I)
DANGLING = {"a", "an", "the", "and", "because", "although", "into", "onto", "very"}
REASONS = {
    "invalid_body": "본문 누락·형식 오류", "empty": "빈 본문",
    "validation_overlap": "practice 본문과 일치(검증 누수 방지)",
    "role_or_system": "역할 토큰·시스템 문구·대화 지시문 혼입",
    "assistant_preamble": "명확한 생성 응답 안내문",
    "refusal": "거절·추가 요청 응답", "encoding_corruption": "깨진 문자·비정상 제어 문자",
    "whitespace_loss": "광범위한 영어 공백 소실", "non_english": "비영어 중심 본문",
    "repetition": "명백한 반복 생성", "truncated": "명백한 잘림",
}


def scorer_normalize():
    node = next(n for n in ast.parse(SCORE.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "normalize")
    scope = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SCORE), "exec"), scope)
    return scope["normalize"]


normalize = scorer_normalize()
_language_identifier = None


def low_english_support(text):
    matches = ENGLISH.finditer(text)
    return sum(1 for _, _match in zip(range(3), matches)) < 3


def quality_reason(raw, text, words, path, rownum, metadata):
    global _language_identifier
    if not text:
        return "empty"
    if (("<" in raw or "[" in raw) and ROLE_TOKEN.search(raw.replace(EOT, " "))) or SYSTEM_TEXT.search(text):
        return "role_or_system"
    roles = {m.lower() for m in ROLE_LABEL.findall(raw)} if ":" in raw else set()
    if (roles & {"user", "human", "prompt", "instruction"}) and (roles & {"assistant", "response"}):
        return "role_or_system"
    if PREAMBLE.search(text) or (META_START.search(text) and META_CONTEXT.search(text[:300])):
        return "assistant_preamble"
    if CLARIFICATION.search(text) or (REFUSAL.search(text) and REFUSAL_CONTEXT.search(text[:350])):
        return "refusal"
    if CONTROL.search(text):
        return "encoding_corruption"
    long_runs = LONG_WORD.findall(text)
    long_tokens = LONG_SPACE_TOKEN.findall(text) if long_runs or len(text) > len(words) * 20 else []
    if long_tokens:
        glued_letters = sum(len(ASCII_LETTER.findall(w)) for w in long_tokens)
        if glued_letters >= 160 and glued_letters > len(ASCII_LETTER.findall(text)) / 2:
            return "whitespace_loss"
    nonlatin = NONLATIN.findall(text)
    if len(nonlatin) >= 80 and len(nonlatin) > 3 * len(ASCII_LETTER.findall(text)):
        return "non_english"
    if len(words) >= 35 and low_english_support(text):
        if _language_identifier is None:
            from langid.langid import LanguageIdentifier, model
            _language_identifier = LanguageIdentifier.from_modelstring(model, norm_probs=True)
        letters = len(ASCII_LETTER.findall(text))
        if letters >= 160 and sum(w.isalpha() for w in words) >= len(words) * .75:
            language, confidence = _language_identifier.classify(text)
            if language != "en" and confidence >= .999:
                return "non_english"
    if len(words) >= 40 and len(set(words)) <= len(words) * .40:
        for match in REPEAT.finditer(text):
            if match.end() - match.start() >= 160 or len(match.group().split()) >= 40:
                return "repetition"
        for match in SYMBOL_REPEAT.finditer(text):
            if len(match.group().split()) >= len(words) * .3:
                return "repetition"
    if raw.count("\n") >= 11:
        lines = [line.strip() for line in raw.splitlines() if line.strip()]
        low_diversity = len(set(lines)) <= len(lines) * .5
        short_loop = len(set(lines)) <= len(lines) * (2 / 3) and sum(len(line.split()) for line in lines) <= len(lines) * 3
        if len(lines) >= 12 and (low_diversity or short_loop):
            if sum(bool(re.match(r"^[A-Za-z]+:\s", line)) for line in lines) >= len(lines) * .8:
                return "repetition"
    terminal = text[-1] in '.!?…"”’\'»)]*'
    if not terminal and (words[-1].lower() in DANGLING or INTRO_ONLY.fullmatch(text)):
        return "truncated"
    if metadata.get("unterminated_final_segment") and not terminal and raw.count('"') % 2:
        return "truncated"
    if path.name == "TinyStoriesV2-GPT4-valid.txt" and rownum == 1 and text.startswith("u don't have to be scared"):
        return "truncated"
    return None


def bodies(path):
    if path.suffix != ".parquet":
        yield from iter_rows(path)
        return
    rownum = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=4096, columns=["story"]):
        for text in batch.column(0).to_pylist():
            rownum += 1
            yield rownum, text, {}


def digest_update(digest, data):
    digest.update(struct.pack("<Q", len(data)))
    digest.update(data)


def main():
    started = time.time()
    OUTPUT.mkdir(exist_ok=True)
    final = OUTPUT / "train.parquet"
    partial = OUTPUT / "train.parquet.partial"
    if final.exists() or partial.exists():
        raise FileExistsError("기존 train.parquet 또는 .partial을 덮어쓰지 않습니다.")
    practice_bytes = PRACTICE.read_bytes()
    practice_hash = hashlib.sha256(practice_bytes).hexdigest()
    practice_stories = [normalize(t) for t in practice_bytes.decode("utf-8").split(EOT) if normalize(t)]
    practice_hashes = {hashlib.sha256(t.encode()).digest() for t in practice_stories}
    sources = [p for name in NAMES for p in files_for(name)]
    assert all(p.resolve().is_relative_to(DATA.resolve()) for p in sources)
    assert PRACTICE.resolve() not in {p.resolve() for p in sources}
    manifest = [{"path": str(p.relative_to(ROOT)), "size": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns} for p in sources]
    score_hash = hashlib.sha256(SCORE.read_bytes()).hexdigest()
    counts = {name: Counter(before=0, after=0, words=0, bytes=0) for name in NAMES}
    examples = defaultdict(list)
    totals = Counter()
    payload_hash = hashlib.sha256()
    buffer = []
    file_ranges = []
    schema = pa.schema([pa.field("text", pa.string(), nullable=False)])
    with pq.ParquetWriter(partial, schema, compression="zstd", compression_level=3, use_dictionary=False) as writer, (OUTPUT / "rejected.jsonl").open("w", encoding="utf-8") as rejected:
        for name in NAMES:
            for path in files_for(name):
                first_output_row = totals["stories"]
                for rownum, raw, metadata in bodies(path):
                    counts[name]["before"] += 1
                    text = normalize(raw) if isinstance(raw, str) else ""
                    words = text.split()
                    data = text.encode("utf-8")
                    fingerprint = hashlib.sha256(data).digest()
                    reason = "invalid_body" if not isinstance(raw, str) else None
                    if reason is None and fingerprint in practice_hashes:
                        reason = "validation_overlap"
                    if reason is None:
                        reason = quality_reason(raw, text, words, path, rownum, metadata)
                    if reason:
                        counts[name][reason] += 1
                        item = {"dataset": name, "file": str(path.relative_to(ROOT)), "record": rownum, "reason": reason, "words": len(words), "text": text}
                        rejected.write(json.dumps(item, ensure_ascii=False) + "\n")
                        if len(examples[reason]) < 5:
                            examples[reason].append({k: (v[:500] if k == "text" else v) for k, v in item.items()})
                        continue
                    counts[name]["after"] += 1
                    counts[name]["words"] += len(words)
                    counts[name]["bytes"] += len(data)
                    totals.update(stories=1, words=len(words), bytes=len(data))
                    digest_update(payload_hash, data)
                    buffer.append(text)
                    if len(buffer) >= 8192:
                        writer.write_table(pa.table({"text": buffer}, schema=schema), row_group_size=8192)
                        buffer.clear()
                file_ranges.append({"file": str(path.relative_to(ROOT)), "output_start_row_zero_based": first_output_row, "kept": totals["stories"] - first_output_row})
                print(json.dumps({"file": path.name, "kept_total": totals["stories"], "seconds": round(time.time() - started)}, ensure_ascii=False), flush=True)
        if buffer:
            writer.write_table(pa.table({"text": buffer}, schema=schema), row_group_size=8192)
    for entry in manifest:
        stat = (ROOT / entry["path"]).stat()
        assert (stat.st_size, stat.st_mtime_ns) == (entry["size"], entry["mtime_ns"])
    assert hashlib.sha256(PRACTICE.read_bytes()).hexdigest() == practice_hash
    assert hashlib.sha256(SCORE.read_bytes()).hexdigest() == score_hash
    expected = totals.copy()
    verified = Counter()
    read_hash = hashlib.sha256()
    parquet = pq.ParquetFile(partial)
    assert parquet.schema_arrow == schema
    for batch in parquet.iter_batches(batch_size=8192):
        for text in batch.column(0).to_pylist():
            assert text and normalize(text) == text
            data = text.encode("utf-8")
            assert hashlib.sha256(data).digest() not in practice_hashes
            verified.update(stories=1, words=len(text.split()), bytes=len(data))
            digest_update(read_hash, data)
    assert verified == expected
    assert read_hash.digest() == payload_hash.digest()
    for name, c in counts.items():
        assert c["before"] == c["after"] + sum(c[r] for r in REASONS)
    partial.rename(final)
    removed = Counter({r: sum(c[r] for c in counts.values()) for r in REASONS})
    result = {
        "datasets": {name: dict(c) for name, c in counts.items()}, "totals": dict(totals),
        "before": sum(c["before"] for c in counts.values()), "removed": sum(removed.values()),
        "removed_by_reason_exclusive": dict(removed), "examples": dict(examples),
        "output": str(final), "file_bytes": final.stat().st_size, "row_groups": parquet.num_row_groups,
        "joined_stream_bytes": totals["bytes"] + max(0, totals["stories"] - 1),
        "practice": {"path": str(PRACTICE), "stories": len(practice_stories), "sha256": practice_hash, "included_in_training": False},
        "validation": {"full_output_readback": True, "normalization_and_nonempty": True, "counts_words_bytes_match": True,
                       "ordered_payload_sha256": payload_hash.hexdigest(), "source_size_mtime_unchanged": True,
                       "practice_sha256_unchanged": True, "practice_exact_content_overlap": 0,
                       "duplicate_removal_applied": False, "score_py_sha256": score_hash},
        "seconds": round(time.time() - started, 2), "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }
    (OUTPUT / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUTPUT / "source_manifest.json").write_text(json.dumps({"sources": manifest, "file_output_ranges": file_ranges}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ["before", "removed", "totals", "file_bytes", "seconds", "peak_rss_mib"]}, ensure_ascii=False), flush=True)



if __name__ == "__main__":
    main()
