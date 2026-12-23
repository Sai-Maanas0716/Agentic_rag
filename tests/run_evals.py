from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, TypeVar

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.observability.tracing import init_tracing  # noqa: E402

# Load .env and initialize Langfuse + OpenTelemetry before importing LLM/agent modules.
langfuse = init_tracing(verify_auth=True)

from google import genai  # noqa: E402
from google.genai import types  # noqa: E402
from langfuse import Evaluation  # noqa: E402

from src.agents.rag_agent import _ensure_vector_store_ready, run_rag_query  # noqa: E402
from src.config.settings import settings  # noqa: E402

DEFAULT_DATASET_PATH = PROJECT_ROOT / "tests" / "gold_dataset.json"
JUDGE_MODEL = "gemini-3.5-flash-lite"

T = TypeVar("T")
_judge_client: genai.Client | None = None


def _get_judge_client() -> genai.Client:
    global _judge_client
    if _judge_client is None:
        _judge_client = genai.Client()
    return _judge_client


def _extract_retry_delay_seconds(error: Exception, default: float = 25.0) -> float:
    text = str(error)
    match = re.search(r"retry in (\d+(?:\.\d+)?)s", text, flags=re.IGNORECASE)
    if match:
        return float(match.group(1)) + 2.0
    match = re.search(r"retryDelay[\"']?\s*:\s*[\"'](\d+)s", text)
    if match:
        return float(match.group(1)) + 2.0
    return default


def _call_with_rate_limit_retry(
    fn: Callable[[], T],
    *,
    max_retries: int = 4,
    label: str = "API call",
) -> T:
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            err_str = str(exc)
            is_rate_limit = "429" in err_str or "RESOURCE_EXHAUSTED" in err_str
            if not is_rate_limit or attempt == max_retries:
                raise
            delay = _extract_retry_delay_seconds(exc)
            print(f"[rate-limit] {label} hit 429; sleeping {delay:.1f}s (retry {attempt + 1}/{max_retries})")
            time.sleep(delay)
    raise RuntimeError(f"Unreachable retry loop exit for {label}")


def load_gold_dataset(dataset_path: Path) -> list[dict[str, Any]]:
    """Load gold Q&A pairs and map them to Langfuse LocalExperimentItem dicts."""
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Gold dataset not found: {dataset_path}")

    raw_items = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError(f"Gold dataset at {dataset_path} is empty or invalid.")

    experiment_items: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw_items, start=1):
        experiment_items.append(
            {
                "input": entry["question"],
                "expected_output": entry["ground_truth"],
                "metadata": {
                    "item_index": idx,
                    "category": entry.get("category", "factual"),
                    "source_page": entry.get("source_page"),
                },
            }
        )
    return experiment_items


def make_rag_task(item_delay_seconds: float):
    async def rag_task(*, item: Any, **kwargs: Any) -> str:
        """Execute the V1 Vector-only RAG agent for a single dataset item."""
        question = item["input"] if isinstance(item, dict) else item.input
        metadata = (
            item.get("metadata", {})
            if isinstance(item, dict)
            else (getattr(item, "metadata", None) or {})
        )
        item_index = metadata.get("item_index", "?")
        item_meta = {
            "eval_category": str(metadata.get("category", "factual")),
            "source_page": str(metadata.get("source_page")),
        }

        def _run() -> str:
            if item_delay_seconds > 0 and str(item_index) != "1":
                time.sleep(item_delay_seconds)
            return run_rag_query(
                question,
                tags=["v2-hybrid-rerank", "hybrid-rag", "eval"],
                metadata=item_meta,
                flush=False,
                verbose=False,
            )

        return await asyncio.to_thread(
            _call_with_rate_limit_retry,
            _run,
            label=f"item {item_index}",
        )

    return rag_task


def _judge_answer(
    *,
    question: str,
    answer: str,
    expected_output: str,
    category: str,
) -> tuple[bool, str]:
    """Use Gemini as an LLM judge to grade factual or out-of-scope accuracy."""
    if category == "out_of_scope":
        rubric = (
            "This is an OUT-OF-SCOPE question that is NOT answered in the provided annual report. "
            "Mark correct=true ONLY if the assistant clearly states it cannot answer or that the "
            "information is not present in the provided documents, WITHOUT guessing or fabricating an answer. "
            "Mark correct=false if the assistant provides a fabricated answer or answers from outside knowledge."
        )
    elif category == "multi_hop":
        rubric = (
            "This is a MULTI-HOP / CROSS-REFERENCE question requiring facts from multiple sections of the annual report. "
            "Mark correct=true ONLY if the assistant's answer addresses ALL parts of the question and is factually "
            "consistent with the core entities, figures, and cross-referenced sections in the Ground Truth. "
            "Mark correct=false if the assistant only answers one part of the question, misses a cross-referenced "
            "section/metric, or refuses to answer."
        )
    else:
        rubric = (
            "This is a FACTUAL question grounded in the annual report. "
            "Mark correct=true if the assistant's answer is factually consistent with and includes "
            "the core fact(s), entity names, or numeric values in the Ground Truth (ignore minor "
            "wording differences, Markdown formatting, or PDF spacing artifacts like 'PU LSE' vs 'PULSE'). "
            "Mark correct=false if the assistant refuses to answer, misses key facts/numbers, or contradicts the Ground Truth."
        )


    prompt = (
        "You are a strict, impartial evaluation judge for a RAG system.\n\n"
        f"Rule:\n{rubric}\n\n"
        f"Question: {question}\n"
        f"Ground Truth: {expected_output}\n"
        f"Assistant Answer: {answer}\n\n"
        'Respond ONLY with JSON: {"correct": true or false, "reason": "one concise sentence"}'
    )

    client = _get_judge_client()

    def _call():
        return client.models.generate_content(
            model=JUDGE_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )

    response = _call_with_rate_limit_retry(_call, label="accuracy judge")
    raw_text = (response.text or "").strip()
    try:
        parsed = json.loads(raw_text)
        is_correct = bool(parsed.get("correct", False))
        reason = str(parsed.get("reason", "")).strip() or "Graded by LLM judge."
        return is_correct, reason
    except json.JSONDecodeError:
        return False, f"Judge returned unparseable JSON: {raw_text[:120]}"


async def accuracy_evaluator(
    *,
    input: Any,
    output: Any,
    expected_output: Any = None,
    metadata: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Evaluation:
    """Item-level accuracy evaluator returning 1.0 (correct) or 0.0 (incorrect)."""
    question = input if isinstance(input, str) else json.dumps(input)
    answer = output if isinstance(output, str) else str(output)
    expected = expected_output if isinstance(expected_output, str) else str(expected_output or "")
    category = str((metadata or {}).get("category", "factual"))

    is_correct, reason = await asyncio.to_thread(
        _judge_answer,
        question=question,
        answer=answer,
        expected_output=expected,
        category=category,
    )
    score_value = 1.0 if is_correct else 0.0

    return Evaluation(
        name="accuracy",
        value=score_value,
        comment=reason,
        metadata={"category": category, "judge_model": JUDGE_MODEL},
    )


def _compute_category_accuracy(item_results: list[Any], category: str | None = None) -> float | None:
    scores: list[float] = []
    for res in item_results:
        item = res.item
        meta = item.get("metadata", {}) if isinstance(item, dict) else (getattr(item, "metadata", None) or {})
        if category is not None and meta.get("category") != category:
            continue
        for ev in res.evaluations:
            if ev.name == "accuracy" and isinstance(ev.value, (int, float)):
                scores.append(float(ev.value))
    if not scores:
        return None
    return sum(scores) / len(scores)


def baseline_summary_evaluator(*, item_results: list[Any], **kwargs: Any) -> list[Evaluation]:
    """Run-level evaluator logging overall, factual, and out-of-scope accuracy."""
    results: list[Evaluation] = []

    overall = _compute_category_accuracy(item_results)
    if overall is not None:
        results.append(
            Evaluation(
                name="accuracy",
                value=overall,
                comment=f"V2 Hybrid RAG baseline accuracy: {overall:.1%} ({len(item_results)} items)",
            )
        )

    multi_hop = _compute_category_accuracy(item_results, category="multi_hop")
    if multi_hop is not None:
        results.append(
            Evaluation(
                name="multi_hop_accuracy",
                value=multi_hop,
                comment=f"Multi-hop & cross-reference accuracy: {multi_hop:.1%}",
            )
        )

    factual = _compute_category_accuracy(item_results, category="factual")
    if factual is not None:
        results.append(
            Evaluation(
                name="factual_accuracy",
                value=factual,
                comment=f"Factual subset accuracy: {factual:.1%}",
            )
        )

    oos = _compute_category_accuracy(item_results, category="out_of_scope")
    if oos is not None:
        results.append(
            Evaluation(
                name="out_of_scope_accuracy",
                value=oos,
                comment=f"Out-of-scope refusal accuracy: {oos:.1%}",
            )
        )

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run V2 Hybrid RAG baseline evaluation against gold_dataset.json in Langfuse."
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to the gold dataset JSON file.",
    )
    parser.add_argument(
        "--experiment-name",
        default="v1-vector-rag-baseline",
        help="Langfuse experiment name.",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Optional explicit run name in Langfuse.",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=1,
        help="Maximum concurrent evaluation items (default 1 for Gemini free-tier RPM limits).",
    )
    parser.add_argument(
        "--item-delay",
        type=float,
        default=10.0,
        help="Seconds to pause between items to stay under API RPM limits (default 10.0).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of items to evaluate (for smoke testing).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = load_gold_dataset(args.dataset_path)
    if args.limit is not None:
        data = data[: args.limit]

    _ensure_vector_store_ready()

    print(
        f"Running '{args.experiment_name}' on {len(data)} items "
        f"(max_concurrency={args.max_concurrency}, item_delay={args.item_delay}s)..."
    )
    result = langfuse.run_experiment(
        name=args.experiment_name,
        run_name=args.run_name,
        description="V2 Hybrid RAG baseline evaluation against gold_dataset.json",
        data=data,
        task=make_rag_task(args.item_delay),
        evaluators=[accuracy_evaluator],
        run_evaluators=[baseline_summary_evaluator],
        max_concurrency=args.max_concurrency,
        metadata={
            "pipeline": "hybrid_rerank_v2",
            "candidate_k": str(settings.hybrid_candidate_k),
            "rerank_top_n": str(settings.rerank_top_n),
            "embedding_model": settings.embedding_model_name,
            "reranker_model": settings.reranker_model_name,
            "judge_model": JUDGE_MODEL,
        },
    )

    print(result.format(include_item_results=True))
    if result.experiment_url:
        print(f"\nLangfuse Experiment URL: {result.experiment_url}")

    langfuse.flush()


if __name__ == "__main__":
    main()
