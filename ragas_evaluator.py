"""Concurrent async RAGAS v0.4.3 real-time scoring and batch golden-set evaluation harness."""

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import inspect
import json
from pathlib import Path
import sys
import types
from typing import Any, Callable, Dict, List, Optional

from openai_config import get_api_key, openai_client_options


def _import_ragas() -> bool:
    """Import RAGAS, applying the VertexAI namespace shim if needed for ragas 0.4.3."""
    try:
        import ragas  # noqa: F401
        return True
    except ImportError:
        try:
            import langchain_community.chat_models
            import langchain_community.llms
            from langchain_google_vertexai import ChatVertexAI, VertexAI

            vertex_mod = types.ModuleType("langchain_community.chat_models.vertexai")
            vertex_mod.ChatVertexAI = ChatVertexAI
            sys.modules["langchain_community.chat_models.vertexai"] = vertex_mod
            langchain_community.chat_models.vertexai = vertex_mod
            if not hasattr(langchain_community.llms, "VertexAI"):
                langchain_community.llms.VertexAI = VertexAI
            import ragas  # noqa: F401
            return True
        except ImportError:
            return False


RAGAS_AVAILABLE = _import_ragas()


def _metric_value(result: Any) -> float:
    value = getattr(result, "value", result)
    return float(value)


def _run_async(coro_factory: Callable[[], Any]) -> Any:
    """Execute an async coroutine safely whether or not an event loop is already active."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro_factory())
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(lambda: asyncio.run(coro_factory())).result()


async def _score_metric(metric: Any, **kwargs: Any) -> float:
    """Evaluate a RAGAS metric via async ascore() when available, else sync score()."""
    if hasattr(metric, "ascore"):
        result = await metric.ascore(**kwargs)
    else:
        result = metric.score(**kwargs)
    return _metric_value(result)


def evaluate_response_quality(
    question: str,
    answer: str,
    contexts: List[str],
    reference: Optional[str] = None,
) -> Dict[str, Any]:
    """Score one response for relevancy, faithfulness, context precision, and optional reference recall."""
    if not isinstance(question, str) or not question.strip():
        return {"error": "Evaluation requires a non-empty question."}
    if not isinstance(answer, str) or not answer.strip():
        return {"error": "Evaluation requires a non-empty answer."}
    if not isinstance(contexts, list) or not contexts or any(
        not isinstance(context, str) or not context.strip() for context in contexts
    ):
        return {"error": "Evaluation requires a non-empty list of text contexts."}

    api_key = get_api_key()
    if not api_key:
        return {"error": "Set OPENAI_API_KEY to run RAGAS evaluation."}
    if not RAGAS_AVAILABLE:
        return {"error": "RAGAS is not installed; install the project requirements."}

    try:
        import openai
        from ragas.embeddings.base import embedding_factory
        from ragas.llms import llm_factory
        import ragas.metrics.collections as collections

        AnswerRelevancy = collections.AnswerRelevancy
        Faithfulness = collections.Faithfulness
        ContextPrecisionWithoutReference = getattr(
            collections, "ContextPrecisionWithoutReference", None
        )
        ContextRecall = getattr(collections, "ContextRecall", None)
        BleuScore = getattr(collections, "BleuScore", None)
        RougeScore = getattr(collections, "RougeScore", None)

        async def _compute() -> Dict[str, Any]:
            client_cls = getattr(openai, "AsyncOpenAI", openai.OpenAI)
            client = client_cls(**openai_client_options(api_key), timeout=90.0)
            try:
                evaluator_llm = llm_factory("gpt-4.1-mini", client=client, max_tokens=8192)
                fallback_llm = llm_factory("gpt-4.1-mini", client=client, max_tokens=16384)
                evaluator_embeddings = embedding_factory(
                    "openai",
                    model="text-embedding-3-small",
                    client=client,
                )

                async def _score_with_retry(metric_builder: Callable[[Any], Any], **kwargs: Any) -> Optional[float]:
                    try:
                        return await _score_metric(metric_builder(evaluator_llm), **kwargs)
                    except Exception as first_exc:
                        if "IncompleteOutput" in type(first_exc).__name__:
                            return await _score_metric(metric_builder(fallback_llm), **kwargs)
                        raise

                tasks: Dict[str, Any] = {
                    "response_relevancy": _score_with_retry(
                        lambda llm: AnswerRelevancy(
                            llm=llm,
                            embeddings=evaluator_embeddings,
                        ),
                        user_input=question,
                        response=answer,
                    ),
                    "faithfulness": _score_with_retry(
                        lambda llm: Faithfulness(llm=llm),
                        user_input=question,
                        response=answer,
                        retrieved_contexts=contexts,
                    ),
                }
                if ContextPrecisionWithoutReference is not None:
                    tasks["context_precision"] = _score_with_retry(
                        lambda llm: ContextPrecisionWithoutReference(llm=llm),
                        user_input=question,
                        response=answer,
                        retrieved_contexts=contexts,
                    )
                if reference is not None and reference.strip() and ContextRecall is not None:
                    tasks["context_recall"] = _score_with_retry(
                        lambda llm: ContextRecall(llm=llm),
                        user_input=question,
                        reference=reference,
                        retrieved_contexts=contexts,
                    )

                task_names = list(tasks.keys())
                outcomes = await asyncio.gather(
                    *(tasks[name] for name in task_names),
                    return_exceptions=True,
                )
                scores: Dict[str, Any] = {}
                errors: List[str] = []
                for name, outcome in zip(task_names, outcomes):
                    if isinstance(outcome, Exception):
                        errors.append(f"{name}: {type(outcome).__name__}")
                    elif outcome is not None:
                        scores[name] = float(outcome)

                if not scores and errors:
                    return {
                        "error": (
                            f"RAGAS evaluation failed ({', '.join(errors)}); "
                            "check the evaluator dependencies and model configuration."
                        )
                    }

                if reference is not None and reference.strip():
                    reference_inputs = {"response": answer, "reference": reference}
                    for metric_key, metric_cls in (
                        ("bleu_score", BleuScore),
                        ("rouge_score", RougeScore),
                    ):
                        if metric_cls is None:
                            continue
                        try:
                            scores[metric_key] = await _score_metric(
                                metric_cls(), **reference_inputs
                            )
                        except ImportError:
                            continue

                return scores
            finally:
                close_fn = getattr(client, "close", None)
                if callable(close_fn):
                    maybe_awaitable = close_fn()
                    if inspect.isawaitable(maybe_awaitable):
                        await maybe_awaitable

        return _run_async(_compute)
    except Exception as exc:
        return {
            "error": (
                "RAGAS evaluation failed "
                f"({type(exc).__name__}); check the evaluator dependencies and model configuration."
            )
        }


def load_evaluation_dataset(dataset_path: str) -> List[Dict[str, str]]:
    """Load JSON-formatted evaluation examples stored in a .txt or .json file."""
    path = Path(dataset_path)
    with path.open("r", encoding="utf-8") as dataset_file:
        examples = json.load(dataset_file)
    if not isinstance(examples, list) or not examples:
        raise ValueError("Evaluation dataset must be a non-empty JSON list.")
    for index, example in enumerate(examples, start=1):
        if not isinstance(example, dict):
            raise ValueError(f"Dataset entry {index} must be a JSON object.")
        if not all(
            isinstance(example.get(field), str) and example[field].strip()
            for field in ("question", "expected_answer", "category")
        ):
            raise ValueError(
                f"Dataset entry {index} must include question, expected_answer, and category text."
            )
    return examples


def evaluate_dataset(
    examples: List[Dict[str, str]],
    retrieve_contexts: Callable[[str], Any],
    generate_answer: Callable[[str, List[str], str], str],
    score_response: Callable[..., Dict[str, Any]] = evaluate_response_quality,
) -> Dict[str, Any]:
    """Evaluate every golden-set example and return per-question scores and metric means."""
    results = []
    metric_totals: Dict[str, float] = {}
    metric_counts: Dict[str, int] = {}
    for example in examples:
        question = example["question"]
        try:
            retrieved = retrieve_contexts(question)
            if isinstance(retrieved, tuple):
                contexts, formatted_context = retrieved
            else:
                contexts = retrieved
                formatted_context = "\n\n".join(contexts)
            answer = generate_answer(question, contexts, formatted_context)
            scores = score_response(
                question,
                answer,
                contexts,
                reference=example["expected_answer"],
            )
        except Exception as exc:
            answer = ""
            scores = {"error": f"Evaluation failed for this question ({type(exc).__name__})."}
        results.append(
            {
                "category": example["category"],
                "question": question,
                "expected_answer": example["expected_answer"],
                "answer": answer,
                "scores": scores,
            }
        )
        for name, score in scores.items():
            if isinstance(score, (int, float)):
                metric_totals[name] = metric_totals.get(name, 0.0) + float(score)
                metric_counts[name] = metric_counts.get(name, 0) + 1

    return {
        "results": results,
        "mean_scores": {
            name: round(metric_totals[name] / metric_counts[name], 4)
            for name in metric_totals
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the NASA RAG golden evaluation dataset.")
    parser.add_argument("--dataset", default="evaluation_dataset.txt")
    parser.add_argument("--chroma-dir", default="./chroma_db_openai")
    parser.add_argument("--collection-name", default="nasa_space_missions_text")
    parser.add_argument("--model", default="gpt-4.1-mini")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--output", help="Optional path to save JSON evaluation results")
    args = parser.parse_args()
    if args.top_k <= 0:
        parser.error("--top-k must be greater than zero.")
    api_key = get_api_key()
    if not api_key:
        parser.error("Set OPENAI_API_KEY before running batch evaluation.")

    import llm_client
    import rag_client

    collection, _, _ = rag_client.initialize_rag_system(
        args.chroma_dir,
        args.collection_name,
    )
    examples = load_evaluation_dataset(args.dataset)

    def retrieve(question: str) -> Any:
        result = rag_client.retrieve_documents(collection, question, args.top_k)
        raw_docs = result["documents"][0]
        metadata = (result.get("metadatas") or [[]])[0]
        contexts = rag_client.format_attributed_contexts(raw_docs, metadata)
        formatted_context = rag_client.format_context(raw_docs, metadata)
        return contexts, formatted_context

    def generate(question: str, contexts: List[str], formatted_context: str) -> str:
        return llm_client.generate_response(
            api_key,
            question,
            formatted_context,
            [],
            args.model,
        )

    summary = evaluate_dataset(examples, retrieve, generate)
    formatted_json = json.dumps(summary, indent=2)
    if args.output:
        Path(args.output).write_text(formatted_json + "\n", encoding="utf-8")
    print(formatted_json)


if __name__ == "__main__":
    main()
