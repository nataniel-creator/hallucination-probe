import argparse
import json
from pathlib import Path

SUMMARY_FILE = "summary.json"


def _collect(args) -> None:
    from probe.collect import collect

    path = collect(
        args.model, args.n, args.out / "raw",
        shots=args.shots, seed=args.seed, device=args.device,
    )
    print(f"signals written to {path}")


def _analyze(args) -> None:
    from probe import report, train
    from probe.collect import SIGNALS_FILE

    summary = train.analyze(args.out / "raw" / SIGNALS_FILE, seed=args.seed)
    (args.out / SUMMARY_FILE).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"report written to {report.write(summary, args.out)}")


def _run(args) -> None:
    _collect(args)
    _analyze(args)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="hallucination-probe",
        description="Test whether internal signals of a small language model predict wrong answers.",
    )
    parser.add_argument("command", choices=("run", "collect", "analyze"))
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--n", type=int, default=3000, help="number of evaluation questions")
    parser.add_argument("--shots", type=int, default=8, help="few-shot examples in the prompt")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    {"run": _run, "collect": _collect, "analyze": _analyze}[args.command](args)


if __name__ == "__main__":
    main()
