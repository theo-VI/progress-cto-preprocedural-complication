"""Command-line entry point for either binary outcome."""
import argparse
import os
import sys
from pathlib import Path


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Input CSV path")
    parser.add_argument("--outcome", required=True, choices=["mace", "perforation"])
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.example.json")),
                        help="JSON column mappings and optional value mappings")
    parser.add_argument("--output", default="results", help="Output root; outcome and run hash are appended")
    parser.add_argument("--comparison", choices=["none", "open-clean"], default="none",
                        help="Optional supplied published score; valid for perforation only")
    parser.add_argument("--encoding", default="utf-8", help="CSV encoding; for example latin1")
    parser.add_argument("--threads", type=int, default=max(1, min(8, (os.cpu_count() or 4)-2)))
    parser.add_argument("--no-resume", action="store_true", help="Recompute this run's checkpoints")
    parser.add_argument("--skip-shap", action="store_true", help="Skip probability-scale SHAP")
    parser.add_argument("--smoke-test", action="store_true", help="Reduced budgets for software testing only")
    return parser


def main():
    # Windows redirected consoles may otherwise reject Unicode table labels.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be at least 1")
    if args.outcome == "mace" and args.comparison != "none":
        parser.error("OPEN-CLEAN predicts perforation; use --comparison none for MACE")
    os.environ.setdefault("MPLCONFIGDIR", str(Path(args.output).resolve() / ".matplotlib_cache"))
    from workflow import run_analysis
    run_analysis(args)


if __name__ == "__main__":
    main()
