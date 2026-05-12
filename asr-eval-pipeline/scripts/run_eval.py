#!/usr/bin/env python
import argparse
from pathlib import Path

from asr_eval.evaluate import evaluate_manifest
from asr_eval.report import write_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ASR evaluation over a CSV manifest.")
    parser.add_argument("--manifest", required=True, help="Path to manifest CSV.")
    parser.add_argument("--model", default="base", help="Whisper model name.")
    parser.add_argument("--output", required=True, help="Path to output results CSV.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = evaluate_manifest(args.manifest, model_name=args.model)
    write_results(results, args.output)

    successful = [row for row in results if row.get("wer") is not None]
    failed = [row for row in results if row.get("wer") is None]
    average_wer = (
        sum(float(row["wer"]) for row in successful) / len(successful)
        if successful
        else None
    )
    average_latency = (
        sum(float(row["latency_seconds"]) for row in successful) / len(successful)
        if successful
        else None
    )

    print("ASR evaluation complete")
    print(f"Manifest: {args.manifest}")
    print(f"Model: {args.model}")
    print(f"Results: {Path(args.output)}")
    print(f"Summary: {Path(args.output).with_name('summary.json')}")
    print(f"Samples: {len(results)} ({len(successful)} successful, {len(failed)} failed)")
    if average_wer is not None:
        print(f"Average WER: {average_wer:.4f}")
    if average_latency is not None:
        print(f"Average latency: {average_latency:.2f}s")
    if failed:
        print("Failures:")
        for row in failed:
            print(f"- {row.get('id') or '<unknown>'}: {row.get('error')}")


if __name__ == "__main__":
    main()
