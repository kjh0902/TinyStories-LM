import json
import signal
import time

import torch
from tokenizers import Tokenizer

from .common import dump, fingerprint, kit_hashes, path
from .data import TokenCache
from .engine import Engine, seed_all
from .evaluation import evaluate, export_bundle
from .model import LanguageModel


def save_checkpoint(filename, engine, cfg, cache, epoch, offset, kind="training"):
    state = {"kind": kind, "config": cfg, "config_fingerprint": fingerprint(cfg),
             "cache_fingerprint": cache.manifest["fingerprint"], "epoch": epoch, "target_offset": offset,
             "engine": engine.state_dict()}
    filename = path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    temp = filename.with_name(filename.name + ".tmp")
    torch.save(state, temp)
    temp.replace(filename)


def train(cfg, run_directory, resume=None):
    run = path(run_directory)
    run.mkdir(parents=True, exist_ok=True)
    if not resume and (run / "config.json").exists():
        raise FileExistsError("기존 run입니다. --resume 또는 새 --run을 지정하세요.")
    before_kit = kit_hashes()
    seed_all(cfg["training"]["seed"])
    torch.set_num_threads(8)
    cache = TokenCache(cfg)
    plan = cache.plan(cfg["training"]["epochs"])
    total_steps = sum(p["steps"] for p in plan)
    model = LanguageModel(cfg["model"]).to(cfg["training"]["device"])
    engine = Engine(model, cfg, total_steps)
    tokenizer = Tokenizer.from_file(str(path(cfg["data"]["tokenizer_dir"]) / "tokenizer.json"))
    epoch, offset = 0, 0
    if resume:
        saved = torch.load(path(resume), map_location=engine.device, weights_only=False)
        assert saved["kind"] == "training", "Smoke checkpoint는 본 학습에 사용할 수 없습니다."
        assert saved["config_fingerprint"] == fingerprint(cfg)
        assert saved["cache_fingerprint"] == cache.manifest["fingerprint"]
        engine.load_state_dict(saved["engine"])
        epoch, offset = saved["epoch"], saved["target_offset"]
    dump(run / "config.json", cfg)
    dump(run / "plan.json", {"epochs": plan, "total_steps": total_steps, "recurrence_step": engine.recurrence_step})
    stop = [False]
    def request_stop(signum, frame): stop[0] = True
    handlers = {s: signal.signal(s, request_stop) for s in (signal.SIGINT, signal.SIGTERM)}
    started = time.monotonic()
    initial_step = engine.global_step
    try:
        with (run / "metrics.jsonl").open("a", encoding="utf-8") as log:
            for e in range(epoch, cfg["training"]["epochs"]):
                stream = cache.epoch(e)
                position = offset if e == epoch else 0
                while position < stream.tokens - 1:
                    step_start = time.monotonic()
                    count, batches = stream.step_batches(position, cfg["training"]["micro_batch"])
                    metrics = engine.step(batches, count)
                    position += count
                    elapsed = time.monotonic() - started
                    metrics.update(epoch=e + 1, global_step=engine.global_step, total_steps=total_steps,
                                   epoch_progress=position / (stream.tokens - 1), elapsed_s=elapsed,
                                   tokens_per_second=count / (time.monotonic() - step_start),
                                   eta_s=elapsed / max(1, engine.global_step - initial_step) * (total_steps - engine.global_step))
                    log.write(json.dumps(metrics) + "\n")
                    if engine.global_step % cfg["training"]["log_interval"] == 0 or metrics["recurrence_activated"]:
                        print(json.dumps(metrics), flush=True); log.flush()
                    if engine.global_step % cfg["training"]["checkpoint_interval"] == 0 or stop[0]:
                        save_checkpoint(run / "latest.pt", engine, cfg, cache, e, position)
                    if stop[0]:
                        print("정상 중단: optimizer step 종료 상태를 latest.pt에 저장했습니다.", flush=True)
                        return
                print(f"Epoch {e + 1}: raw/EMA validation", flush=True)
                save_checkpoint(run / "latest.pt", engine, cfg, cache, e, position)
                raw = evaluate(model, tokenizer, cfg["data"]["practice"])
                ema = evaluate(model, tokenizer, cfg["data"]["practice"], engine.ema)
                epoch_result = {"epoch": e + 1, "raw": raw, "ema": ema, "global_step": engine.global_step}
                print(json.dumps(epoch_result), flush=True)
                log.write(json.dumps(epoch_result) + "\n"); log.flush()
                submission_root = run / "submissions" / f"epoch_{e + 1:02d}"
                epoch_result["raw_export"] = export_bundle(model, tokenizer, submission_root / "raw", cfg["model"]["context"], replace=True)
                epoch_result["ema_export"] = export_bundle(model, tokenizer, submission_root / "ema", cfg["model"]["context"], engine.ema, replace=True)
                dump(run / f"epoch_{e + 1:02d}.json", epoch_result)
                save_checkpoint(run / f"epoch_{e + 1:02d}.pt", engine, cfg, cache, e + 1, 0)
                save_checkpoint(run / "latest.pt", engine, cfg, cache, e + 1, 0)
        print("본 학습 완료", flush=True)
    finally:
        for s, handler in handlers.items(): signal.signal(s, handler)
        assert kit_hashes() == before_kit
