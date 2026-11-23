"""Check a leaderboard submission and score it in bits per byte on a text.

    python score.py SUBMISSION_DIR TEXT_FILE [OUT.json] [--device cpu|cuda]

A submission directory holds three files:
  model.ts        TorchScript; model(ids) with ids a LongTensor (1, T), T <= context,
                  returns logits (1, T, V); the logits at position t may use tokens 0..t only
  tokenizer.json  see tok.py
  meta.json       {"context": 256, "arch": "transformer", "notes": "..."}

The text is whitespace-normalized (runs of whitespace become one space, <|endoftext|> is
dropped). Every token after the first is scored once, with sliding windows of `context`
tokens (at most 1024) that move by a quarter window, so every token sees at least three
quarters of the context. The score is the total negative log2-likelihood divided by the
number of UTF-8 bytes: bits per byte, lower is better, comparable across tokenizers.
"""
import json, math, os, sys, time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tok as toklib

MAX_PARAMS = 25_000_000
MAX_BYTES = 100 * 1024 * 1024
MAX_CONTEXT = 1024


class Rejected(Exception):
    pass


def normalize(raw):
    return " ".join(raw.replace("<|endoftext|>", " ").split())


def load_submission(sub, device):
    names = sorted(os.listdir(sub))
    for need in ("model.ts", "tokenizer.json", "meta.json"):
        if need not in names:
            raise Rejected(f"missing {need}")
    size = sum(os.path.getsize(os.path.join(sub, f)) for f in names)
    if size > MAX_BYTES:
        raise Rejected(f"submission is {size / 2**20:.0f} MB; the limit is 100 MB")
    meta = json.load(open(os.path.join(sub, "meta.json")))
    ctx = meta.get("context")
    if not isinstance(ctx, int) or not 2 <= ctx <= 100_000:
        raise Rejected("meta.json: context must be an integer >= 2")
    try:
        tk = toklib.load(os.path.join(sub, "tokenizer.json"))
    except Exception as e:
        raise Rejected(f"tokenizer.json: {e}")
    try:
        model = torch.jit.load(os.path.join(sub, "model.ts"), map_location=device).eval()
    except Exception as e:
        raise Rejected(f"model.ts does not load as TorchScript: {type(e).__name__}: {e}"[:400])
    params = sum(p.numel() for p in model.parameters())
    if params > MAX_PARAMS:
        raise Rejected(f"{params / 1e6:.1f} M parameters; the limit is 25 M")
    return model, tk, meta, params


@torch.no_grad()
def check_model(model, ids, W, device):
    """Shape, finite values, and causality: changing later tokens must not change earlier logits."""
    x = torch.tensor(ids[:W], device=device)[None]
    try:
        out = model(x)
    except Exception as e:
        raise Rejected(f"model(ids) fails on a (1, {x.shape[1]}) input: {type(e).__name__}: {e}"[:400])
    if not (isinstance(out, torch.Tensor) and out.dim() == 3 and out.shape[:2] == x.shape):
        raise Rejected(f"model(ids) must return logits of shape (1, T, V); got "
                       f"{tuple(out.shape) if isinstance(out, torch.Tensor) else type(out).__name__}")
    V = out.shape[2]
    if max(ids) >= V:
        raise Rejected(f"the tokenizer produces id {max(ids)} but the model has only {V} outputs")
    if not torch.isfinite(out).all():
        raise Rejected("the logits contain NaN or inf")
    g = torch.Generator().manual_seed(0)
    for j in sorted({1, W // 4, W // 2, (3 * W) // 4, W - 1}):
        if j < 1 or j >= x.shape[1]:
            continue
        x2 = x.clone()
        x2[0, j:] = torch.randint(0, V, (x.shape[1] - j,), generator=g).to(device)
        d = (model(x2)[0, :j].float() - out[0, :j].float()).abs().max().item()
        if d > 1e-3 * max(1.0, out[0, :j].float().abs().max().item()):
            raise Rejected(f"not causal: changing tokens from position {j} on changes the logits "
                           f"before it (max difference {d:.3g})")
    one = model(x[:, :1])
    if one.shape[:2] != (1, 1):
        raise Rejected("model(ids) fails on a single token")
    return V


@torch.no_grad()
def nll_per_target(model, ids, W, V, device):
    """-ln p of every target 1..n-1; sliding windows, stride W // 4."""
    n, stride = len(ids), max(1, W // 4)
    t_ids = torch.tensor(ids, device=device)
    plan, done = [], 0                                   # (start, end, done): score targets done+1..end
    while done < n - 1:
        end = min(done + (W if done == 0 else stride), n - 1)
        plan.append((max(0, end - W), end, done))
        done = end
    nll = torch.zeros(n, dtype=torch.float64)
    bs = max(1, min(64, int(2e8 // (W * V))))
    full = [p for p in plan if p[1] - p[0] == W]
    rest = [p for p in plan if p[1] - p[0] != W]
    batches = [full[i:i + bs] for i in range(0, len(full), bs)] + [[p] for p in rest]
    for b in batches:
        L = b[0][1] - b[0][0]
        x = torch.stack([t_ids[s:e] for s, e, _ in b])
        y = torch.stack([t_ids[s + 1:e + 1] for s, e, _ in b])
        lp = F.log_softmax(model(x).float(), -1).gather(2, y[..., None])[..., 0]
        for k, (s, e, d) in enumerate(b):
            nll[d + 1:e + 1] = -lp[k, d - s:e - s].double().cpu()
    return nll


def score(sub, text_path, device=None, n_blocks=200):
    t0 = time.time()
    devices = [device] if device else (["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    text = normalize(open(text_path, encoding="utf-8").read())
    for k, device in enumerate(devices):                 # a traced model may only run on the CPU
        try:
            return _score(sub, text, device, n_blocks, t0)
        except Rejected:
            if k == len(devices) - 1:
                raise


def _score(sub, text, device, n_blocks, t0):
    model, tk, meta, params = load_submission(sub, device)
    try:
        ids = tk.encode(text)
    except Exception as e:
        raise Rejected(f"the tokenizer fails on the text: {e}"[:400])
    if tk.decode(ids) != text:
        raise Rejected("tokenizer round trip fails: decode(encode(text)) != text")
    W = min(meta["context"], MAX_CONTEXT)
    V = check_model(model, ids, W, device)
    nll = nll_per_target(model, ids, W, V, device)
    nbytes = len(text.encode("utf-8"))
    bits = nll.sum().item() / math.log(2)
    # blocks for the bootstrap: contiguous runs of targets, bytes shared out per token
    tb = torch.tensor([tk.token_bytes(i) for i in ids], dtype=torch.float64)
    tb *= nbytes / tb.sum()
    edges = torch.linspace(1, len(ids), n_blocks + 1).long()
    blocks = [[round(nll[a:b].sum().item() / math.log(2), 3), round(tb[a:b].sum().item(), 1)]
              for a, b in zip(edges[:-1].tolist(), edges[1:].tolist())]
    return {"ok": True, "bpb": round(bits / nbytes, 5), "tokens": len(ids), "bytes": nbytes,
            "bytes_per_token": round(nbytes / len(ids), 3), "params": params, "vocab": V,
            "context": meta["context"], "window": W, "arch": str(meta.get("arch", ""))[:40],
            "seconds": round(time.time() - t0, 1), "device": device, "blocks": blocks}


def bootstrap(blocks, n=2000, seed=0):
    """95 % interval of bits per byte, resampling blocks."""
    g = torch.Generator().manual_seed(seed)
    b = torch.tensor(blocks, dtype=torch.float64)
    idx = torch.randint(0, len(b), (n, len(b)), generator=g)
    s = b[idx].sum(1)
    r = (s[:, 0] / s[:, 1]).sort().values
    return round(r[int(0.025 * n)].item(), 4), round(r[int(0.975 * n)].item(), 4)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    device = None
    if "--device" in sys.argv:
        device = sys.argv[sys.argv.index("--device") + 1]
        args.remove(device)
    sub, text = args[0], args[1]
    out = args[2] if len(args) > 2 else None
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    try:
        res = score(sub, text, device)
    except Rejected as e:
        res = {"ok": False, "error": str(e)}
    except Exception as e:                               # anything else is also a rejection
        res = {"ok": False, "error": f"{type(e).__name__}: {e}"[:400]}
    if out:
        json.dump(res, open(out, "w"))
    print(json.dumps({k: v for k, v in res.items() if k != "blocks"}))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
