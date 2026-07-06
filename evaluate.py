"""Evaluation harness: runs the 10 simple + 10 complex questions through CineBot,
measuring response time and a heuristic retrieval-relevance score, and writes a
markdown report to evaluation_results.md.

The complex questions run sequentially on a single thread (memory persists across
them: C1 states a sci-fi preference, C3 states a horror dislike, and C9 relies on
the agent recalling the sci-fi preference from C1).

Run with: uv run --active python evaluate.py
Requires Ollama running locally with the llama3.2:3b model pulled.
"""

import time
from pathlib import Path

from langchain.messages import HumanMessage, ToolMessage

from graph import build_graph
from questions import COMPLEX_QUESTIONS, SIMPLE_QUESTIONS

OUTPUT_FILE = Path(__file__).parent / "evaluation_results.md"


def _extract_retrieved_text(messages) -> str:
    return "\n".join(str(m.content) for m in messages if isinstance(m, ToolMessage))


def _relevance_hit(retrieved_text: str, expected_movies: list[str]) -> tuple[int, int]:
    hits = sum(1 for title in expected_movies if title.lower() in retrieved_text.lower())
    return hits, len(expected_movies)


def run_question(agent, config, question: str, expected_movies: list[str]) -> dict:
    # Complex questions share one thread so memory persists across them; "messages"
    # therefore holds the WHOLE conversation so far, not just this turn. Snapshot the
    # length beforehand so relevance is scored only on what THIS question retrieved.
    existing = agent.get_state(config).values.get("messages", [])
    prior_len = len(existing)

    start = time.perf_counter()
    response = agent.invoke({"messages": [HumanMessage(content=question)]}, config)
    elapsed = time.perf_counter() - start

    new_messages = response["messages"][prior_len:]
    retrieved_text = _extract_retrieved_text(new_messages)
    hits, total = _relevance_hit(retrieved_text, expected_movies)

    return {
        "answer": response["messages"][-1].content,
        "elapsed_s": round(elapsed, 2),
        "relevance_hits": hits,
        "relevance_total": total,
    }


def run_suite(label: str, questions: list[dict], thread_id: str, agent) -> list[dict]:
    config = {"configurable": {"thread_id": thread_id}}
    results = []
    for q in questions:
        print(f"[{label}] {q['id']}: {q['question']}")
        result = run_question(agent, config, q["question"], q["expected_movies"])
        result.update({"id": q["id"], "question": q["question"]})
        results.append(result)
        print(f"  -> {result['elapsed_s']}s | relevance {result['relevance_hits']}/{result['relevance_total']}")
    return results


def to_markdown(simple_results: list[dict], complex_results: list[dict]) -> str:
    lines = ["# Resultats d'evaluation -- CineBot\n"]

    for label, results in (("Questions simples", simple_results), ("Questions complexes", complex_results)):
        lines.append(f"## {label}\n")
        lines.append("| ID | Question | Temps (s) | Pertinence | Reponse (extrait) |")
        lines.append("|---|---|---|---|---|")
        for r in results:
            snippet = r["answer"].replace("\n", " ").replace("|", "/")[:120]
            lines.append(
                f"| {r['id']} | {r['question']} | {r['elapsed_s']} | "
                f"{r['relevance_hits']}/{r['relevance_total']} | {snippet}... |"
            )
        lines.append("")

    all_results = simple_results + complex_results
    avg_time = sum(r["elapsed_s"] for r in all_results) / len(all_results)
    total_hits = sum(r["relevance_hits"] for r in all_results)
    total_expected = sum(r["relevance_total"] for r in all_results)

    lines.append("## Synthese\n")
    lines.append(f"- Temps de reponse moyen : {avg_time:.2f}s")
    lines.append(
        f"- Pertinence globale des documents recuperes : {total_hits}/{total_expected} "
        f"({100 * total_hits / total_expected:.0f}%)"
    )
    lines.append(f"- Nombre de questions evaluees : {len(all_results)}")
    lines.append(
        "\n_Note : la pertinence est mesuree automatiquement (presence du/des titre(s) "
        "attendu(s) dans les documents retournes par search_movies_rag). La qualite "
        "redactionnelle des reponses reste a evaluer manuellement a partir de la colonne "
        "'Reponse (extrait)' ci-dessus._"
    )
    return "\n".join(lines)


if __name__ == "__main__":
    agent = build_graph()

    simple_results = run_suite("SIMPLE", SIMPLE_QUESTIONS, "eval-simple", agent)
    complex_results = run_suite("COMPLEX", COMPLEX_QUESTIONS, "eval-complex", agent)

    report = to_markdown(simple_results, complex_results)
    OUTPUT_FILE.write_text(report, encoding="utf-8")
    print(f"\nReport written to {OUTPUT_FILE}")
