"""Command line interface: ``dysarthria-detect {predict,export,serve}``."""

from __future__ import annotations

import argparse
import json
import os
import sys

MODEL_ENV = "DYSARTHRIA_MODEL"


def _add_model_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("model (either --model, or the three notebook files)")
    g.add_argument("--model", help=f"exported model folder or Hugging Face repo id (default: ${MODEL_ENV})")
    g.add_argument("--lora", help="dysarthria_lora_final.pt from the notebook")
    g.add_argument("--head", help="dysarthria_head_final.pt from the notebook")
    g.add_argument("--meta", help="model_meta.json from the notebook (optional)")
    g.add_argument("--max-seconds", type=float, help="override clip length used in training")
    g.add_argument("--threshold", type=float, help="override decision threshold")
    g.add_argument("--device", help="cpu / cuda (default: cuda if available)")


def load_detector(args):
    from .detector import DysarthriaDetector

    if args.lora or args.head:
        if not (args.lora and args.head):
            sys.exit("--lora and --head must be given together")
        return DysarthriaDetector.from_notebook_outputs(
            args.lora, args.head, args.meta,
            max_seconds=args.max_seconds, threshold=args.threshold, device=args.device,
        )
    model = args.model or os.environ.get(MODEL_ENV)
    if not model:
        sys.exit(f"no model given: use --model, set ${MODEL_ENV}, or pass --lora/--head")
    det = DysarthriaDetector.from_pretrained(model, threshold=args.threshold, device=args.device)
    if args.max_seconds:
        det.config.max_seconds = args.max_seconds
    return det


def cmd_predict(args) -> int:
    from .audio import AudioTooShortError

    det = load_detector(args)
    status = 0
    for path in args.files:
        try:
            pred = det.predict(path, long_audio=args.long_audio)
        except (AudioTooShortError, ValueError, OSError) as e:
            status = 1
            if args.json:
                print(json.dumps({"file": path, "error": str(e)}))
            else:
                print(f"{path}: error: {e}", file=sys.stderr)
            continue
        if args.json:
            print(json.dumps({"file": path, **pred.to_dict()}))
        else:
            print(f"{path}: {pred.label_name}  p(dysarthric)={pred.probability:.3f}  "
                  f"(threshold {pred.threshold:.3f}, {pred.seconds_analysed:.1f}s analysed)")
    return status


def cmd_export(args) -> int:
    det = load_detector(args)
    out = det.save_pretrained(args.out)
    print(f"Wrote {out}/ ({', '.join(sorted(os.listdir(out)))})")
    print(json.dumps(det.config.__dict__, indent=2))
    return 0


def cmd_serve(args) -> int:
    import uvicorn

    from .api import create_app

    uvicorn.run(create_app(load_detector(args)), host=args.host, port=args.port)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="dysarthria-detect",
                                     description="Dysarthric speech detection (research use only)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("predict", help="classify audio files")
    p.add_argument("files", nargs="+")
    p.add_argument("--long-audio", choices=["truncate", "windows"], default="truncate")
    p.add_argument("--json", action="store_true", help="one JSON object per line")
    _add_model_args(p)
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("export", help="convert notebook .pt files to a slim, uploadable model folder")
    p.add_argument("--out", required=True)
    _add_model_args(p)
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("serve", help="run the REST API")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    _add_model_args(p)
    p.set_defaults(func=cmd_serve)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
