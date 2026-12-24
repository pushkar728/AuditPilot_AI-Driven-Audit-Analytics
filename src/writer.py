import argparse
import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

OUT_DIR = Path("workpapers")

SYSTEM_PROMPT = """You are an audit assistant who drafts audit working papers.

Rules you must follow:
1. Use ONLY the facts in the evidence package and the policy excerpts you are given.
   Never invent amounts, dates, names, invoice numbers, or events.
2. The tests are risk indicators, not proof. Use words like "indicates", "may" and
   "requires follow-up". Never state that fraud occurred.
3. Cite policies only by the IDs provided, written like [POL-02].
4. If a triggered test has no matching policy, write "No specific policy matched".
5. Amounts are in Indian rupees (Rs).
6. Do not call vendors "active" and do not assign risk levels such as "moderate" or "high".
   Quote the risk_score only as a number.
7. If split_analysis is present, state its group_total and group_total_vs_limit exactly
   as given. Do not do your own arithmetic.
8. For look-alike vendors, compare their transaction counts. A look-alike with a long
   history may be a separate legitimate company, while one with very few transactions
   is more suspicious.

Write the working paper in Markdown with exactly these sections:
## 1. Transaction details
## 2. Tests triggered
## 3. Evidence examined
## 4. Policy reference
## 5. Assessment
## 6. Recommended follow-up
Keep it under 350 words."""


def get_client_and_model():
    key = os.getenv("GROQ_API_KEY")
    if not key or key.startswith("paste_"):
        raise SystemExit("GROQ_API_KEY is missing. Put it in the .env file.")
    return Groq(api_key=key), os.getenv("GROQ_MODEL", "")


class WorkpaperWriter:
    def __init__(self):
        self.client, self.model = get_client_and_model()
        if not self.model or self.model.startswith("choose"):
            raise SystemExit("GROQ_MODEL is missing. Run --list-models and set it in .env.")

    def write(self, evidence, policies):
        user_message = (
            "EVIDENCE PACKAGE (JSON):\n"
            + json.dumps(evidence, indent=2)
            + "\n\nPOLICIES RETRIEVED (JSON):\n"
            + json.dumps(policies, indent=2)
            + "\n\nWrite the working paper now."
        )
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0.2,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
        )
        text = response.choices[0].message.content

        # Guardrail: every policy the model cites must be one we actually retrieved
        allowed = {p["policy_id"] for p in policies}
        cited = set(re.findall(r"POL-\d\d", text))
        invented = cited - allowed
        return text, sorted(invented)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--list-models", action="store_true", help="show models your key can use")
    parser.add_argument("--txn_id", type=int, help="write a working paper for this transaction")
    parser.add_argument("--n", type=int, default=1, help="how many top-risk rows to write")
    args = parser.parse_args()

    if args.list_models:
        client, _ = get_client_and_model()
        for m in sorted(client.models.list().data, key=lambda m: m.id):
            print(m.id)
        return

    # Imported here so --list-models stays fast (these load the 1M-row ledger)
    from src.investigator import Investigator
    from src.policy_retriever import PolicyRetriever

    inv, retriever, writer = Investigator(), PolicyRetriever(), WorkpaperWriter()
    ids = [args.txn_id] if args.txn_id else inv.top_risk(args.n)

    OUT_DIR.mkdir(exist_ok=True)
    for txn_id in ids:
        evidence = inv.investigate(txn_id)
        policies = retriever.retrieve(evidence)
        text, invented = writer.write(evidence, policies)

        path = OUT_DIR / f"WP-{txn_id}.md"
        path.write_text(text, encoding="utf-8")
        print(f"\n===== Working paper for transaction {txn_id} =====\n")
        print(text)
        if invented:
            print(f"\n!! WARNING: the model cited policies that were not retrieved: {invented}")
        print(f"\nSaved {path}")


if __name__ == "__main__":
    main()