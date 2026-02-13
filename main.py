"""
stratify — CLI Entry Point
=================================
Command-line interface for the stratify pipeline.

Usage:
    python main.py --pdf document.pdf --question "What is the revenue?"
    python main.py --pdf document.pdf --interactive
"""

from __future__ import annotations

import argparse
import sys

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from stratify.pipeline import stratifyPipeline
from stratify.answer.extractor import AnswerResult

console = Console()


def _print_result(result: AnswerResult) -> None:
    """Pretty-print an AnswerResult to the terminal."""

    # ── Status badge ──────────────────────────────────────────
    status_styles = {
        "ok": ("✔ ANSWERED", "bold green"),
        "low_confidence": ("⚠ LOW CONFIDENCE", "bold yellow"),
        "no_answer": ("✖ NO ANSWER", "bold red"),
    }
    label, style = status_styles.get(result.status, ("?", "bold"))

    # ── Answer panel ──────────────────────────────────────────
    console.print()
    console.print(
        Panel(
            Text(result.best_answer or "(no answer)", style="white"),
            title=f"[{style}]{label}[/{style}]  confidence={result.confidence:.2%}",
            border_style="cyan",
            padding=(1, 2),
        )
    )

    # ── Candidates table ──────────────────────────────────────
    if result.candidates:
        table = Table(
            title="Candidate Answers",
            show_lines=True,
            header_style="bold magenta",
        )
        table.add_column("#", style="dim", width=3)
        table.add_column("Answer", max_width=60)
        table.add_column("Score", justify="right", width=8)
        table.add_column("Page", justify="center", width=6)
        table.add_column("Type", width=12)

        for i, c in enumerate(result.candidates, 1):
            table.add_row(
                str(i),
                c.answer[:60],
                f"{c.score:.4f}",
                str(c.page_number),
                c.section_type,
            )

        console.print(table)
    console.print()


def _interactive(pipeline: stratifyPipeline) -> None:
    """Interactive question loop."""
    console.print(
        "\n[bold cyan]Interactive mode[/bold cyan] — type your questions, "
        "'quit' to exit.\n"
    )
    while True:
        try:
            question = console.input("[bold]Q: [/bold]").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue

        result = pipeline.query(question)
        _print_result(result)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="stratify",
        description=(
            "End-to-End Document Intelligence & Neural Semantic Retrieval System. "
            "Ingest a PDF and ask natural-language questions."
        ),
    )
    parser.add_argument(
        "--pdf", required=True, type=str,
        help="Path to the PDF document to process.",
    )
    parser.add_argument(
        "--question", "-q", type=str, default=None,
        help="Question to ask about the document.",
    )
    parser.add_argument(
        "--interactive", "-i", action="store_true",
        help="Enter interactive mode for multiple questions.",
    )
    parser.add_argument(
        "--config", "-c", type=str, default="config.yaml",
        help="Path to the configuration file (default: config.yaml).",
    )
    parser.add_argument(
        "--save-index", action="store_true",
        help="Save the FAISS index to disk after ingestion.",
    )

    args = parser.parse_args()

    if not args.question and not args.interactive:
        parser.error("Provide --question or --interactive.")

    # ── Banner ────────────────────────────────────────────────
    console.print(
        Panel(
            "[bold white]stratify[/bold white]\n"
            "[dim]End-to-End Document Intelligence & Neural Semantic Retrieval[/dim]",
            style="cyan",
            padding=(1, 4),
        )
    )

    # ── Pipeline ──────────────────────────────────────────────
    pipe = stratifyPipeline(config_path=args.config)

    console.print(f"\n[bold]Ingesting:[/bold] {args.pdf}\n")
    pipe.ingest(args.pdf)

    if args.save_index:
        pipe.save_index()

    # ── Query ─────────────────────────────────────────────────
    if args.interactive:
        _interactive(pipe)
    else:
        result = pipe.query(args.question)
        _print_result(result)


if __name__ == "__main__":
    main()
