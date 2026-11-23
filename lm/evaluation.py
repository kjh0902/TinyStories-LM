from contextlib import nullcontext
import json
import math
import shutil
import time

import torch
from tokenizers import Tokenizer

from .common import dump, kit, path, sha256
from .model import LanguageModel


class TemperatureScaled(torch.nn.Module):
    __constants__ = ["temperature"]

    def __init__(self, model, temperature):
        super().__init__()
        self.model = model
        self.temperature = temperature

    def forward(self, ids):
        return self.model(ids) / self.temperature


@torch.no_grad()
def evaluate(model, tokenizer, practice, ema=None):
    score, _ = kit()
    text = score.normalize(path(practice).read_text(encoding="utf-8"))
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    assert tokenizer.decode(ids, skip_special_tokens=False) == text
    device = str(next(model.parameters()).device)
    was_training = model.training
    started = time.monotonic()
    with ema.apply(model) if ema is not None else nullcontext():
        model.eval()
        nll = score.nll_per_target(model, ids, min(model.rope_cos.size(2), score.MAX_CONTEXT), tokenizer.get_vocab_size(), device)
    model.train(was_training)
    return {"bpb": nll.sum().item() / math.log(2) / len(text.encode("utf-8")), "tokens": len(ids),
            "bytes": len(text.encode("utf-8")), "seconds": time.monotonic() - started}


def export_bundle(model, tokenizer, directory, context=1024, ema=None, replace=False, temperature=1.0):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive.")
    _, submit = kit()
    directory = path(directory)
    if directory.exists() and not replace:
        raise FileExistsError(directory)
    stage = directory.with_name(directory.name + ".building")
    if stage.exists(): shutil.rmtree(stage)
    start = time.monotonic()
    with ema.apply(model) if ema is not None else nullcontext():
        exported = model if temperature == 1.0 else TemperatureScaled(model, temperature)
        submit.export(exported, tokenizer, str(stage), context=context,
                      arch=f"MobileLLM 14L{'-R16' if model.recurrence else ''}", check=False)
    metadata = json.loads((stage / "meta.json").read_text())
    metadata.update(recurrence=model.recurrence, precision="float32", temperature=temperature)
    dump(stage / "meta.json", metadata)
    loaded = torch.jit.load(str(stage / "model.ts"), map_location="cpu")
    count = sum(p.numel() for p in loaded.parameters())
    size = sum(p.stat().st_size for p in stage.iterdir())
    assert count == sum(p.numel() for p in model.parameters()) <= 25_000_000
    assert size <= 100 * 1024 * 1024
    assert all(p.dtype == torch.float32 for p in loaded.parameters())
    del loaded
    if directory.exists(): shutil.rmtree(directory)
    stage.rename(directory)
    return {"directory": str(directory), "parameters": count, "bytes": size,
            "seconds": time.monotonic() - start, "recurrence": model.recurrence,
            "sha256": {p.name: sha256(p) for p in sorted(directory.iterdir())}}



def export_checkpoint(cfg, checkpoint, output, use_ema, temperature=1.1):
    state = torch.load(path(checkpoint), map_location="cpu", weights_only=False)
    assert state["config"]["model"] == cfg["model"]
    model = LanguageModel(cfg["model"])
    model.load_state_dict(state["engine"]["model"])
    model.recurrence = state["engine"]["recurrence"]
    if use_ema:
        with torch.no_grad():
            for n, p in model.named_parameters(): p.copy_(state["engine"]["ema"][n])
    tokenizer = Tokenizer.from_file(str(path(cfg["data"]["tokenizer_dir"]) / "tokenizer.json"))
    result = export_bundle(model, tokenizer, output, cfg["model"]["context"], temperature=temperature)
    print(json.dumps(result), flush=True)

