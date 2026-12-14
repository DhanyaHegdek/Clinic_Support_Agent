import json
from pathlib import Path

from app.retrieval.search import search

CASES = Path(__file__).parent / "retrieval_cases.jsonl"
MODES = ["vector", "keyword", "hybrid"]
LIMIT = 5


def first_correct_rank(results, expected_pages):
    for rank, r in enumerate(results, start=1):
        if r["page"] in expected_pages:
            return rank
    return None


def main():
    cases = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines() if line.strip()]
    stats = {m: [] for m in MODES}
    for case in cases:
        for mode in MODES:
            results = search(case["q"], mode=mode, limit=LIMIT)
            rank = first_correct_rank(results, case["pages"])
            stats[mode].append((case, rank, [r["page"] for r in results[:3]]))

    n = len(cases)
    print(f"\n{n} questions. Top-{LIMIT} chunks per search. 'Hit@1' = best chunk is on a correct page.\n")
    print(f"{'mode':<9} {'hit@1':>8} {'hit@3':>8} {'MRR':>8}")
    for mode in MODES:
        ranks = [r for _, r, _ in stats[mode]]
        hit1 = sum(1 for r in ranks if r == 1)
        hit3 = sum(1 for r in ranks if r is not None and r <= 3)
        mrr = sum(1 / r for r in ranks if r) / n
        print(f"{mode:<9} {hit1:>3}/{n:<4} {hit3:>3}/{n:<4} {mrr:>8.2f}")

    print("\nHit@1 by question type:")
    for t in ("paraphrase", "exact"):
        row = []
        for mode in MODES:
            sel = [r for c, r, _ in stats[mode] if c["type"] == t]
            row.append(f"{mode} {sum(1 for r in sel if r == 1)}/{len(sel)}")
        print(f"  {t:<11}" + "   ".join(row))

    print("\nMisses (best chunk not on a correct page):")
    for mode in MODES:
        for case, rank, got in stats[mode]:
            if rank != 1:
                print(f"  [{mode}] {case['q']!r}  expected {case['pages']}  top-3 pages {got}  first correct rank: {rank}")


if __name__ == "__main__":
    main()