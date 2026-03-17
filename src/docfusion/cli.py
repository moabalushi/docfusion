"""
Command-line interface for document pipeline (train / predict).
Production entry point: docfusion train | docfusion predict
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from docfusion.pipeline import DocumentPipeline


def cmd_train(args: argparse.Namespace) -> int:
    pipeline = DocumentPipeline(ocr_device=None)
    stats = pipeline.train(
        args.train_dir,
        args.work_dir,
        extraction_epochs=args.epochs,
        extraction_batch_size=args.batch_size,
    )
    print("Pipeline train finished.")
    print(f"  Train dir:     {stats['train_dir']}")
    print(f"  Work dir:      {stats['work_dir']}")
    print(f"  Records:      {stats['num_records']}")
    print(f"  With OCR:     {stats['num_with_ocr']}")
    print(f"  Cleaned:      {stats['cleaned_jsonl']}")
    print(f"  Stats:        {stats['work_dir']}/pipeline_stats.json")
    if stats.get("extraction_model_dir"):
        print(f"  Model:        {stats['extraction_model_dir']}")
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    pipeline = DocumentPipeline(ocr_device=None)
    pipeline.predict(
        args.model_dir,
        args.data_dir,
        args.output,
    )
    print("Pipeline predict finished.")
    print(f"  Output: {args.output}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="docfusion",
        description="DocFusion document pipeline: understanding + extraction.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # train
    train_p = subparsers.add_parser("train", help="Train pipeline (OCR + extraction model)")
    train_p.add_argument("--train-dir", type=Path, default=Path("dummy_data/train"), help="Directory with train.jsonl and images/")
    train_p.add_argument("--work-dir", type=Path, default=Path("work/pipeline"), help="Output directory")
    train_p.add_argument("--epochs", type=int, default=3, help="Extraction training epochs")
    train_p.add_argument("--batch-size", type=int, default=1, help="Extraction batch size")
    train_p.set_defaults(func=cmd_train)

    # predict
    pred_p = subparsers.add_parser("predict", help="Run extraction and write predictions")
    pred_p.add_argument("--model-dir", type=Path, required=True, help="Path to saved extraction model")
    pred_p.add_argument("--data-dir", type=Path, required=True, help="Directory with test.jsonl and images/")
    pred_p.add_argument("--output", type=Path, required=True, help="Output JSONL path")
    pred_p.set_defaults(func=cmd_predict)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
