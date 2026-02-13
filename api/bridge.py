"""
stratify — Python Bridge Server
=======================================
Lightweight Flask service exposing the retrieval pipeline
to the Go API gateway over HTTP.

Run:
    python -m api.bridge
"""

from __future__ import annotations

import json
import sys
import os
import traceback
from pathlib import Path

from flask import Flask, request, jsonify

# Ensure the project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from stratify.pipeline import stratifyPipeline

app = Flask(__name__)

# ── Global pipeline instance ────────────────────────────────────
_pipeline: stratifyPipeline | None = None


def _get_pipeline() -> stratifyPipeline:
    """Lazy-init the pipeline."""
    global _pipeline
    if _pipeline is None:
        config_path = os.environ.get(
            "stratify_CONFIG",
            str(PROJECT_ROOT / "config.yaml"),
        )
        _pipeline = stratifyPipeline(config_path=config_path)
    return _pipeline


# ── Endpoints ───────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/ingest", methods=["POST"])
def ingest():
    """
    Ingest a PDF file.

    Expects JSON: { "pdf_path": "/absolute/path/to/file.pdf" }
    """
    data = request.get_json(force=True)
    pdf_path = data.get("pdf_path")

    if not pdf_path or not Path(pdf_path).exists():
        return jsonify({"error": f"File not found: {pdf_path}"}), 400

    try:
        pipe = _get_pipeline()
        summary = pipe.ingest(pdf_path)
        return jsonify(summary)

    except Exception as exc:
        traceback.print_exc()
        return jsonify({"error": str(exc)}), 500


@app.route("/retrieve", methods=["POST"])
def retrieve():
    """
    Retrieve ranked passages for a query.

    Expects JSON: { "query": "..." }
    Returns: ranked passages with calibrated [0,1] scores.
    """
    data = request.get_json(force=True)
    query = data.get("query", "").strip()

    if not query:
        return jsonify({"error": "No query provided"}), 400

    pipe = _get_pipeline()
    if not pipe._indexed:
        return jsonify({"error": "No document indexed. Upload a PDF first."}), 400

    try:
        result = pipe.retrieve(query)
        return jsonify(result.to_dict())
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"error": str(exc)}), 500


@app.route("/generate", methods=["POST"])
def generate():
    """
    Retrieve + optional LLM generation.

    Expects JSON: { "query": "..." }
    Returns: passages + generated response (if provider configured).
    """
    data = request.get_json(force=True)
    query = data.get("query", "").strip()

    if not query:
        return jsonify({"error": "No query provided"}), 400

    pipe = _get_pipeline()
    if not pipe._indexed:
        return jsonify({"error": "No document indexed. Upload a PDF first."}), 400

    try:
        output = pipe.generate(query)
        return jsonify(output)
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"error": str(exc)}), 500


@app.route("/query", methods=["POST"])
def query():
    """
    Legacy query endpoint — redirects to retrieve.

    Expects JSON: { "question": "..." }
    """
    data = request.get_json(force=True)
    question = data.get("question", "").strip()

    if not question:
        return jsonify({"error": "No question provided"}), 400

    pipe = _get_pipeline()
    if not pipe._indexed:
        return jsonify({"error": "No document indexed. Upload a PDF first."}), 400

    try:
        result = pipe.retrieve(question)
        return jsonify(result.to_dict())
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"error": str(exc)}), 500


@app.route("/status", methods=["GET"])
def status():
    """Return current pipeline status and configuration."""
    pipe = _get_pipeline()
    return jsonify(pipe.status())


@app.route("/feedback", methods=["GET"])
def feedback():
    """
    Return recent entries from the feedback JSONL log.

    Query param: ?limit=20
    """
    limit = request.args.get("limit", 20, type=int)
    pipe = _get_pipeline()
    log_path = Path(pipe.cfg.feedback.feedback_log_path)

    entries = []
    if log_path.exists():
        with open(log_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        for line in lines[-limit:]:
            try:
                entries.append(json.loads(line.strip()))
            except json.JSONDecodeError:
                continue

    return jsonify({"entries": entries, "total": len(entries)})


# ── Main ────────────────────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("BRIDGE_PORT", 9090))
    print(f"stratify Python bridge starting on :{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
