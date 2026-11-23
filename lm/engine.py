from contextlib import contextmanager, nullcontext
import math
import random

import numpy as np
import torch
from torch.nn import functional as F


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {n: p.detach().clone().float() for n, p in model.named_parameters()}
        self.resets = 0

    @torch.no_grad()
    def reset(self, model):
        for n, p in model.named_parameters(): self.shadow[n].copy_(p)
        self.resets += 1

    @torch.no_grad()
    def update(self, model):
        for n, p in model.named_parameters(): self.shadow[n].lerp_(p.detach(), 1 - self.decay)

    @contextmanager
    def apply(self, model):
        original = {n: p.detach().clone() for n, p in model.named_parameters()}
        with torch.no_grad():
            for n, p in model.named_parameters(): p.copy_(self.shadow[n])
        try:
            yield
        finally:
            with torch.no_grad():
                for n, p in model.named_parameters(): p.copy_(original[n])


class Schedule:
    def __init__(self, cfg, total):
        self.total = total
        self.warmup = max(1, math.ceil(total * cfg["warmup_fraction"]))
        self.peak, self.minimum = cfg["peak_lr"], cfg["min_lr"]
        self.completed = 0

    def lr(self):
        j = self.completed + 1
        if j <= self.warmup: return self.peak * j / self.warmup
        fraction = min(1, (j - self.warmup) / max(1, self.total - self.warmup))
        return self.minimum + .5 * (self.peak - self.minimum) * (1 + math.cos(math.pi * fraction))

    def state_dict(self): return dict(vars(self))

    def load_state_dict(self, state):
        assert self.total == state["total"]
        self.__dict__.update(state)


class Engine:
    def __init__(self, model, cfg, total_steps):
        self.model, self.cfg = model, cfg
        self.device = next(model.parameters()).device
        opt, tr = cfg["optimizer"], cfg["training"]
        muon, embedding, norms = [], [], []
        for name, parameter in model.named_parameters():
            if name == "embedding.weight": embedding.append(parameter)
            elif parameter.ndim == 2: muon.append(parameter)
            else: norms.append(parameter)
        groups = muon + embedding + norms
        assert len({id(p) for p in groups}) == len(groups) == len(list(model.parameters()))
        assert {id(p) for p in groups} == {id(p) for p in model.parameters()}
        self.muon = torch.optim.Muon(muon, lr=tr["peak_lr"], momentum=opt["muon_momentum"], nesterov=True,
                                     ns_steps=opt["muon_ns_steps"], weight_decay=opt["weight_decay"], adjust_lr_fn="match_rms_adamw")
        self.adam = torch.optim.AdamW([{"params": embedding, "weight_decay": opt["weight_decay"]}, {"params": norms, "weight_decay": 0.0}],
                                      lr=tr["peak_lr"], betas=(opt["adam_beta1"], opt["adam_beta2"]), eps=opt["adam_eps"], fused=self.device.type == "cuda")
        self.partition = {"muon_tensors": len(muon), "adam_tensors": len(embedding) + len(norms),
                          "muon_parameters": sum(p.numel() for p in muon), "adam_parameters": sum(p.numel() for p in embedding + norms)}
        self.schedule = Schedule(tr, total_steps)
        self.ema = EMA(model, tr["ema_decay"])
        self.global_step = 0
        self.recurrence_step = math.ceil(total_steps * tr["recurrence_fraction"])

    def activate_recurrence(self):
        if not self.model.recurrence and self.global_step >= self.recurrence_step:
            self.model.recurrence = True
            self.ema.reset(self.model)
            return True
        return False

    def step(self, batches, target_count):
        activated = self.activate_recurrence()
        lr = self.schedule.lr()
        for optimizer in (self.muon, self.adam):
            for group in optimizer.param_groups: group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
        self.model.train()
        nll = torch.zeros((), device=self.device)
        for x, y in batches:
            x, y = torch.as_tensor(x, device=self.device), torch.as_tensor(y, device=self.device)
            amp = torch.autocast("cuda", dtype=torch.bfloat16) if self.device.type == "cuda" else nullcontext()
            with amp: logits = self.model(x)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
            (loss / target_count).backward()
            nll += loss.detach()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg["training"]["clip_norm"], error_if_nonfinite=True)
        self.muon.step(); self.adam.step(); self.ema.update(self.model)
        self.global_step += 1; self.schedule.completed += 1
        return {"loss": float(nll / target_count), "lr": lr, "gradient_norm": float(norm),
                "tokens": target_count, "recurrence": self.model.recurrence, "recurrence_activated": activated}

    def state_dict(self):
        return {"model": self.model.state_dict(), "muon": self.muon.state_dict(), "adam": self.adam.state_dict(),
                "scheduler": self.schedule.state_dict(), "ema": self.ema.shadow, "ema_resets": self.ema.resets,
                "global_step": self.global_step, "recurrence": self.model.recurrence, "recurrence_step": self.recurrence_step,
                "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}}

    def load_state_dict(self, state):
        self.model.load_state_dict(state["model"])
        self.model.recurrence = state["recurrence"]
        self.muon.load_state_dict(state["muon"]); self.adam.load_state_dict(state["adam"])
        self.schedule.load_state_dict(state["scheduler"])
        self.ema.shadow = {n: t.to(self.device, dtype=torch.float32) for n, t in state["ema"].items()}
        self.ema.resets = state["ema_resets"]
        self.global_step = state["global_step"]
        assert self.recurrence_step == state["recurrence_step"]
        random.setstate(state["rng"]["python"]); np.random.set_state(state["rng"]["numpy"])
        torch.set_rng_state(state["rng"]["torch"].cpu())
        if self.device.type == "cuda" and state["rng"]["cuda"] is not None:
            torch.cuda.set_rng_state_all([r.cpu() for r in state["rng"]["cuda"]])
