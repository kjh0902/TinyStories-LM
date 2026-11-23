import argparse

from .common import load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["tokenizer", "cache", "train", "export"])
    parser.add_argument("--config")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--run", default="runs/main")
    parser.add_argument("--resume")
    parser.add_argument("--checkpoint")
    parser.add_argument("--output")
    parser.add_argument("--ema", action="store_true")
    parser.add_argument("--temperature", type=float, help="Export temperature (default: 1.1)")
    args = parser.parse_args()
    if args.temperature is not None and args.command != "export":
        parser.error("--temperature is only available for export.")
    if args.resume and args.command != "train":
        parser.error("--resume은 train에서만 사용할 수 있습니다.")
    if args.ema and args.command != "export":
        parser.error("--ema는 export에서만 사용할 수 있습니다.")
    if args.force and args.command not in ("tokenizer", "cache"):
        parser.error("--force는 tokenizer/cache에서만 사용할 수 있습니다.")
    cfg = load_config(args.config)
    if args.command in ["tokenizer", "cache"]:
        from .prepare import train_tokenizer, build_cache
        (train_tokenizer if args.command == "tokenizer" else build_cache)(cfg, args.force)
    elif args.command == "train":
        from .train import train
        train(cfg, args.run, args.resume)
    else:
        from .evaluation import export_checkpoint
        if not args.checkpoint or not args.output:
            parser.error("export에는 --checkpoint 및 --output이 필요합니다.")
        export_checkpoint(cfg, args.checkpoint, args.output, args.ema,
                          1.1 if args.temperature is None else args.temperature)


if __name__ == "__main__":
    main()
