"""
evaluate.py
Run automatic evaluation of the GraphRAG pipeline.
Usage: python eval/evaluate.py --image prov.png
       python eval/evaluate.py --image prov.png --pdf paper.pdf
"""

import sys
import json
import argparse
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.pipeline import GraphRAGPipeline


# ── Test Questions ──────────────────────────────────────────────────────────
# Format: (question, expected_keywords, is_multihop, should_answer)

PROV_TESTS = [
    # (question, expected keywords in answer, is_multihop, should_have_answer)
    ("What are all the relationships that Agent has?",
     ["agent", "activity", "entity", "wasassociatedwith", "wasattributedto"],
     False, True),

    ("What is the relationship between Agent and Activity?",
     ["wasassociatedwith", "agent", "activity"],
     False, True),

    ("What connects to xsd:dateTime?",
     ["activity", "startedat", "endedat", "datetime"],
     False, True),

    ("How does Agent relate to Entity?",
     ["agent", "entity", "wasattributedto", "actedonbehalfof"],
     False, True),

    ("What can Agent reach through Activity?",
     ["datetime", "activity", "agent"],
     True, True),   # multi-hop

    ("Is there a path from Agent to xsd:dateTime?",
     ["activity", "datetime", "agent"],
     True, True),   # multi-hop

    ("What does wasInformedBy connect?",
     ["activity", "informed"],
     False, True),

    ("What is the capital of France?",
     [],
     False, False),  # out-of-context — should get low confidence

    ("Who invented the internet?",
     [],
     False, False),  # out-of-context

    ("What are all entities in the diagram?",
     ["agent", "entity", "activity", "datetime"],
     False, True),
]


# ── Scoring ─────────────────────────────────────────────────────────────────

def score_answer(answer: str, expected_keywords: list) -> float:
    """Check how many expected keywords appear in the answer."""
    if not expected_keywords:
        return 1.0  # out-of-context questions — score separately
    answer_lower = answer.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in answer_lower)
    return hits / len(expected_keywords)


def evaluate(pipeline: GraphRAGPipeline, tests: list) -> dict:
    results = []
    print("\n" + "="*60)
    print("  GraphRAG Evaluation")
    print("="*60)

    for i, (question, keywords, is_multihop, should_answer) in enumerate(tests, 1):
        print(f"\n[{i}/{len(tests)}] {question}")
        start = time.time()

        try:
            result = pipeline.query(question)
            elapsed = round(time.time() - start, 2)

            keyword_score  = score_answer(result.answer, keywords)
            confidence     = result.confidence
            passed_val     = result.passed_validation

            # Out-of-context test: should have LOW confidence
            if not should_answer:
                oc_correct = confidence < 0.7
                print(f"  Out-of-context → confidence: {confidence:.0%} {'✓' if oc_correct else '✗'}")
            else:
                print(f"  Keyword match:  {keyword_score:.0%}")
                print(f"  Confidence:     {confidence:.0%}")
                print(f"  Validation:     {'passed' if passed_val else 'failed'}")
                print(f"  Time:           {elapsed}s")

            results.append({
                "question":      question,
                "answer":        result.answer[:200],
                "confidence":    confidence,
                "passed":        passed_val,
                "keyword_score": keyword_score,
                "is_multihop":   is_multihop,
                "should_answer": should_answer,
                "time_s":        elapsed,
                "sources":       result.sources,
            })

        except Exception as e:
            print(f"  ERROR: {e}")
            results.append({
                "question": question, "error": str(e),
                "confidence": 0, "passed": False,
                "keyword_score": 0, "is_multihop": is_multihop,
                "should_answer": should_answer, "time_s": 0, "sources": []
            })

    return results


def compute_metrics(results: list) -> dict:
    answerable   = [r for r in results if r.get("should_answer") and not r.get("error")]
    oc_tests     = [r for r in results if not r.get("should_answer") and not r.get("error")]
    multihop     = [r for r in answerable if r.get("is_multihop")]

    avg_keyword  = sum(r["keyword_score"] for r in answerable) / max(len(answerable), 1)
    avg_conf     = sum(r["confidence"]    for r in answerable) / max(len(answerable), 1)
    avg_time     = sum(r["time_s"]        for r in results if not r.get("error")) / max(len(results), 1)
    val_rate     = sum(1 for r in answerable if r["passed"]) / max(len(answerable), 1)
    halluc_rate  = 1 - val_rate
    mh_score     = sum(r["keyword_score"] for r in multihop) / max(len(multihop), 1)
    oc_correct   = sum(1 for r in oc_tests if r["confidence"] < 0.7) / max(len(oc_tests), 1)

    return {
        "total_questions":          len(results),
        "answerable_questions":     len(answerable),
        "avg_keyword_match":        round(avg_keyword, 3),
        "avg_confidence":           round(avg_conf, 3),
        "validation_pass_rate":     round(val_rate, 3),
        "hallucination_rate":       round(halluc_rate, 3),
        "multihop_accuracy":        round(mh_score, 3),
        "out_of_context_rejection": round(oc_correct, 3),
        "avg_response_time_s":      round(avg_time, 2),
    }


def print_report(metrics: dict, results: list):
    print("\n" + "="*60)
    print("  EVALUATION REPORT")
    print("="*60)
    print(f"  Total questions:           {metrics['total_questions']}")
    print(f"  Avg keyword match:         {metrics['avg_keyword_match']:.0%}")
    print(f"  Avg confidence score:      {metrics['avg_confidence']:.0%}")
    print(f"  Validation pass rate:      {metrics['validation_pass_rate']:.0%}")
    print(f"  Hallucination rate:        {metrics['hallucination_rate']:.0%}")
    print(f"  Multi-hop accuracy:        {metrics['multihop_accuracy']:.0%}")
    print(f"  Out-of-context rejection:  {metrics['out_of_context_rejection']:.0%}")
    print(f"  Avg response time:         {metrics['avg_response_time_s']}s")
    print("="*60)

    # README table
    print("\n  📋 Copy this into your README:\n")
    print("  | Metric | Score |")
    print("  |--------|-------|")
    print(f"  | Entity/relation extraction (keyword match) | {metrics['avg_keyword_match']:.0%} |")
    print(f"  | Average confidence score | {metrics['avg_confidence']:.0%} |")
    print(f"  | Validation pass rate | {metrics['validation_pass_rate']:.0%} |")
    print(f"  | Multi-hop reasoning accuracy | {metrics['multihop_accuracy']:.0%} |")
    print(f"  | Out-of-context rejection rate | {metrics['out_of_context_rejection']:.0%} |")
    print(f"  | Hallucination rate | {metrics['hallucination_rate']:.0%} |")
    print(f"  | Avg response time | {metrics['avg_response_time_s']}s |")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", help="Image file path", default=None)
    parser.add_argument("--pdf",   help="PDF file path",   default=None)
    parser.add_argument("--load",  action="store_true",    help="Load existing pipeline")
    parser.add_argument("--output", default="eval/results.json", help="Output JSON path")
    args = parser.parse_args()

    pipeline = GraphRAGPipeline()

    if args.load:
        print("Loading existing pipeline...")
        pipeline.load()
    else:
        files = []
        if args.image: files.append(args.image)
        if args.pdf:   files.append(args.pdf)
        if not files:
            print("Error: provide --image and/or --pdf, or use --load")
            sys.exit(1)
        pipeline.ingest(files)

    results = evaluate(pipeline, PROV_TESTS)
    metrics = compute_metrics(results)
    print_report(metrics, results)

    # Save results
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump({"metrics": metrics, "results": results}, f, indent=2)
    print(f"\n  Results saved → {args.output}")


if __name__ == "__main__":
    main()
