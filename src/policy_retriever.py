import chromadb
from chromadb.utils import embedding_functions

from src.investigator import TESTS, Investigator

CHROMA_PATH = "data/chroma"
COLLECTION = "audit_policies"
MODEL_NAME = "all-MiniLM-L6-v2"
MAX_DISTANCE = 0.65
TOP_K = 2

# What to search for, per test (keyed by the evidence text from the Investigator)
QUERY_FOR = {
    TESTS["flag_weekend"]: "payment posted on a Saturday or Sunday",
    TESTS["flag_round_amount"]: "payment is an exact round sum of thousands of rupees",
    TESTS["flag_split_invoice"]: "several payments just under the approval limit on the same day",
    TESTS["flag_dup_vendor"]: "supplier name appears twice with slightly different spelling",
    TESTS["flag_benford_vendor"]: "vendor amounts do not follow the expected first digit distribution",
}


class PolicyRetriever:
    def __init__(self):
        embedder = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=MODEL_NAME)
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        self.collection = client.get_collection(name=COLLECTION, embedding_function=embedder)

    def retrieve(self, evidence):
        """Return the policies that apply to one evidence package."""
        queries = [(t, QUERY_FOR[t]) for t in evidence["tests_triggered"] if t in QUERY_FOR]

        best = {}
        if queries:
            result = self.collection.query(
                query_texts=[q for _, q in queries], n_results=TOP_K
            )
            for (test, _), ids, docs, metas, dists in zip(
                queries, result["ids"], result["documents"],
                result["metadatas"], result["distances"],
            ):
                for chunk_id, doc, meta, dist in zip(ids, docs, metas, dists):
                    if dist > MAX_DISTANCE:
                        continue
                    pid = meta["policy_id"]
                    entry = best.setdefault(pid, {
                        "policy_id": pid, "title": meta["title"],
                        "excerpts": {}, "triggered_by": set(), "distance": dist,
                    })
                    entry["excerpts"][chunk_id] = doc
                    entry["triggered_by"].add(test)
                    entry["distance"] = min(entry["distance"], dist)

        policies = []
        for entry in sorted(best.values(), key=lambda e: e["distance"]):
            policies.append({
                "policy_id": entry["policy_id"],
                "title": entry["title"],
                "excerpts": [entry["excerpts"][k] for k in sorted(entry["excerpts"])],
                "triggered_by": sorted(entry["triggered_by"]),
                "distance": round(entry["distance"], 3),
            })

        # Every investigated item must follow the documentation standard (POL-07)
        doc_std = self.collection.get(where={"policy_id": "POL-07"})
        policies.append({
            "policy_id": "POL-07",
            "title": "Audit working paper documentation",
            "excerpts": doc_std["documents"],
            "triggered_by": ["always applies"],
            "distance": None,
        })
        return policies


def main():
    inv = Investigator()
    retriever = PolicyRetriever()

    for txn_id in inv.top_risk(2):
        evidence = inv.investigate(txn_id)
        tx = evidence["transaction"]
        print(f"\nTRANSACTION {txn_id}: {tx['vendor_name']}, {tx['amount']:,.2f}, {tx['weekday']}")
        print("Tests triggered:")
        for t in evidence["tests_triggered"]:
            print(f"  - {t}")
        print("Policies found:")
        for p in retriever.retrieve(evidence):
            print(f"  {p['policy_id']} {p['title']} (distance {p['distance']})")
            print(f"      because: {', '.join(p['triggered_by'])}")
        print("-" * 60)


if __name__ == "__main__":
    main()