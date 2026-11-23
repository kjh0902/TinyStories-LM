"""Submit a language model to the class leaderboard.

1. In your notebook or training script, after training:

       from submit import export
       export(model, tokenizer, "submission", context=256)

   `model` maps token ids (1, T) to logits (1, T, V) and must be causal. `tokenizer` is your
   A3 Tokenizer, the string "bytes", a list of characters (one id each), or a Hugging Face
   tokenizer. export() saves model.ts (TorchScript), tokenizer.json and meta.json, checks
   that the saved model gives the same logits as yours, and scores it on practice.txt.

2. From a terminal (or a notebook cell with !):

       python submit.py check submission              # free, as often as you like
       python submit.py upload submission --token tk_...
       python submit.py status --token tk_...         # your team's submissions and scores

The practice score uses practice.txt: 96 public stories written the same way as the board's
unpublished texts (TinyStories-style stories, stories in many genres, and fables), so
the two numbers are close but not equal. Each team has 2 scored uploads per day (Korea time); rejected uploads do
not count. The final ranking uses each team's LAST accepted upload before the freeze
(Wed 2 Dec 23:59), scored on a separate private set.
"""
import copy, io, json, os, sys, tarfile, urllib.error, urllib.request, warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
URL = os.environ.get("LB_URL", "https://43-200-229-123.nip.io/lb")
PRACTICE = os.path.join(HERE, "practice.txt")


def _tokenizer_json(tokenizer):
    if isinstance(tokenizer, str) and tokenizer == "bytes":
        return {"type": "bytes"}
    if isinstance(tokenizer, (list, tuple)) and all(isinstance(c, str) and len(c) == 1 for c in tokenizer):
        return {"type": "chars", "chars": list(tokenizer)}
    if hasattr(tokenizer, "vocab") and hasattr(tokenizer, "merges") and isinstance(tokenizer.vocab, dict):
        return {"type": "a3-bpe", "vocab": {str(k): bytes(v).hex() for k, v in tokenizer.vocab.items()},
                "merges": [[int(a), int(b)] for a, b in tokenizer.merges]}
    hf = getattr(tokenizer, "backend_tokenizer", tokenizer)   # transformers fast tokenizer or `tokenizers`
    if hasattr(hf, "to_str"):
        return {"type": "hf", "json": json.loads(hf.to_str())}
    raise TypeError("tokenizer: pass your A3 Tokenizer, 'bytes', a list of characters, "
                    "or a Hugging Face tokenizer")


def export(model, tokenizer, out_dir="submission", context=256, arch="", check=True):
    import torch
    m = copy.deepcopy(model).cpu().eval()
    os.makedirs(out_dir, exist_ok=True)
    tj = _tokenizer_json(tokenizer)
    json.dump(tj, open(os.path.join(out_dir, "tokenizer.json"), "w"))
    import tok as toklib
    V = toklib.load(os.path.join(out_dir, "tokenizer.json")).vocab_size
    with torch.no_grad():
        x = torch.randint(0, V, (1, context))
        ref = m(x)
        ts = None
        for how in ("trace", "script"):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")      # tracer warnings; the outputs are compared below
                    cand = torch.jit.trace(m, x, check_trace=False) if how == "trace" else torch.jit.script(m)
                ok = all(torch.allclose(cand(x[:, :T]), m(x[:, :T]), atol=1e-4, rtol=1e-4)
                         for T in sorted({1, 7, max(1, context // 2), context}))
            except Exception:
                ok = False
            if ok:
                ts = cand
                break
        if ts is None:
            raise RuntimeError("could not save the model as TorchScript with the same outputs at "
                               "lengths 1, 7, context/2 and context. Make forward() take only the "
                               "ids tensor and avoid Python-side branching on the input length.")
    ts.save(os.path.join(out_dir, "model.ts"))
    params = sum(p.numel() for p in m.parameters())
    json.dump({"context": int(context), "arch": arch or type(model).__name__, "params": params},
              open(os.path.join(out_dir, "meta.json"), "w"))
    print(f"saved {out_dir}/: model.ts ({params / 1e6:.2f} M parameters), tokenizer.json "
          f"({tj['type']}), meta.json (context {context})")
    if check:
        return check_dir(out_dir)


def check_dir(sub):
    import score
    try:
        res = score.score(sub, PRACTICE, device="cpu")
    except score.Rejected as e:
        print("REJECTED:", e)
        return None
    print(f"OK. Practice score: {res['bpb']:.4f} bits per byte ({res['tokens']} tokens, "
          f"{res['bytes_per_token']} bytes per token, {res['seconds']} s). "
          f"The board scores unpublished stories, so its number will differ.")
    return res["bpb"]


def _token(args):
    if "--token" in args:
        return args[args.index("--token") + 1]
    t = os.environ.get("LB_TOKEN")
    if not t and os.path.exists(os.path.expanduser("~/.lb_token")):
        t = open(os.path.expanduser("~/.lb_token")).read().strip()
    if not t:
        sys.exit("give your token: --token tk_... (or set LB_TOKEN)")
    return t


def _request(path, token, data=None):
    req = urllib.request.Request(URL + path, data=data, method="POST" if data is not None else "GET",
                                 headers={"Authorization": "Bearer " + token,
                                          "Content-Type": "application/gzip"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return json.loads(e.read())
        except Exception:
            return {"error": f"HTTP {e.code}"}


def upload(sub, token):
    if check_dir(sub) is None:
        sys.exit("not uploaded: fix the problem above first")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for f in ("model.ts", "tokenizer.json", "meta.json"):
            tf.add(os.path.join(sub, f), arcname=f)
    print(f"uploading {buf.tell() / 2**20:.1f} MB ...")
    r = _request("/upload", token, buf.getvalue())
    print(json.dumps(r, indent=1, ensure_ascii=False))


def status(token):
    r = _request("/status", token)
    if "error" in r:
        sys.exit(r["error"])
    print(f"team: {r.get('team')}   uploads left today: {r.get('remaining_today')}")
    for u in r.get("uploads", []):
        print(f"  {u['time']}  {u['id']}  {u.get('status', 'queued'):9s}  "
              f"{u.get('bpb', '') or ''}  {u.get('error', '') or ''}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0] not in ("check", "upload", "status"):
        sys.exit(__doc__)
    if a[0] == "check":
        sys.exit(0 if check_dir(a[1]) is not None else 1)
    if a[0] == "upload":
        upload(a[1], _token(a))
    else:
        status(_token(a))
