import argparse
import json
import re

from dotenv import load_dotenv

from src.writer import get_client_and_model

load_dotenv()

FLAGS = {
    "flag_weekend": "weekend",
    "flag_round_amount": "round",
    "flag_split_invoice": "split",
    "flag_dup_vendor": "dup_vendor",
    "flag_benford_vendor": "benford",
    "flag_iforest": "iforest",
}
SORT_COLUMNS = ["risk_score", "amount", "posting_date"]
HIGH_RISK = 3
MAX_ROWS = 50
DEFAULT_ROWS = 10

SYSTEM_PROMPT = f"""You translate an auditor's question about a ledger into a JSON filter.
Reply with ONE JSON object and nothing else (no markdown, no explanation).

Allowed keys (leave out anything the question does not mention):
- "min_risk_score": integer 0-6
- "year": integer, "quarter": integer 1-4, "month": integer 1-12
- "vendor_name_contains": string
- "vendor_id": string like "V0145"
- "account_name_contains": string
- "posted_by": string like "user19"
- "min_amount": number, "max_amount": number
- "tests": list using only these names: {list(FLAGS)}
- "sort_by": one of {SORT_COLUMNS}
- "descending": true or false
- "limit": integer 1-{MAX_ROWS}

Context:
- The ledger covers calendar year 2025 (plus a few postings in early January 2026).
  If the question names a quarter or month but no year, use year 2025.
- Quarters are calendar quarters (Q1 = Jan-Mar, Q3 = Jul-Sep).
- "high-risk" means min_risk_score {HIGH_RISK}.
- Weekend postings -> flag_weekend; round amounts -> flag_round_amount;
  split invoices -> flag_split_invoice; duplicate vendors -> flag_dup_vendor;
  Benford or first-digit problems -> flag_benford_vendor;
  anomalies or unusual -> flag_iforest.
- If the question does not say how many, use limit {DEFAULT_ROWS}.
  Default sort: risk_score, descending.
"""


def parse_filter(client, model, question):
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
    )
    text = response.choices[0].message.content or ""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("the model did not return a JSON filter")
    return json.loads(match.group(0))


def clean_filter(raw):
    """Keep only allowed keys, with safe values. Anything else is dropped."""
    f = {}

    def number(key, low, high, kind):
        value = raw.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            f[key] = kind(min(max(value, low), high))

    number("min_risk_score", 0, 6, int)
    number("year", 2000, 2100, int)
    number("quarter", 1, 4, int)
    number("month", 1, 12, int)
    number("min_amount", 0, 1e12, float)
    number("max_amount", 0, 1e12, float)

    for key in ["vendor_name_contains", "vendor_id", "account_name_contains", "posted_by"]:
        value = raw.get(key)
        if isinstance(value, str) and value.strip():
            f[key] = value.strip()

    tests = raw.get("tests")
    if isinstance(tests, list):
        f["tests"] = [t for t in tests if t in FLAGS]

    f["sort_by"] = raw.get("sort_by") if raw.get("sort_by") in SORT_COLUMNS else "risk_score"
    f["descending"] = raw.get("descending") is not False
    limit = raw.get("limit")
    if isinstance(limit, (int, float)) and not isinstance(limit, bool):
        f["limit"] = int(min(max(limit, 1), MAX_ROWS))
    else:
        f["limit"] = DEFAULT_ROWS
    return f


def run_filter(df, f):
    mask = df["txn_id"].notna()
    if "min_risk_score" in f:
        mask &= df["risk_score"] >= f["min_risk_score"]
    if "year" in f:
        mask &= df["posting_date"].dt.year == f["year"]
    if "quarter" in f:
        mask &= df["posting_date"].dt.quarter == f["quarter"]
    if "month" in f:
        mask &= df["posting_date"].dt.month == f["month"]
    if "vendor_name_contains" in f:
        mask &= df["vendor_name"].str.contains(f["vendor_name_contains"], case=False, regex=False)
    if "vendor_id" in f:
        mask &= df["vendor_id"].str.upper() == f["vendor_id"].upper()
    if "account_name_contains" in f:
        mask &= df["account_name"].str.contains(f["account_name_contains"], case=False, regex=False)
    if "posted_by" in f:
        mask &= df["posted_by"].str.lower() == f["posted_by"].lower()
    if "min_amount" in f:
        mask &= df["amount"] >= f["min_amount"]
    if "max_amount" in f:
        mask &= df["amount"] <= f["max_amount"]
    for flag in f.get("tests", []):
        mask &= df[flag] == 1

    result = df[mask]
    by = [f["sort_by"]] + (["amount"] if f["sort_by"] != "amount" else [])
    ascending = [not f["descending"]] + ([False] if f["sort_by"] != "amount" else [])
    return result.sort_values(by, ascending=ascending).head(f["limit"]), int(mask.sum())


def show(result, total):
    print(f"\nMatching transactions: {total:,} (showing {len(result)})")
    if result.empty:
        return
    table = result.assign(
        date=result["posting_date"].dt.strftime("%Y-%m-%d"),
        amount=result["amount"].map("{:,.2f}".format),
        tests=result.apply(
            lambda r: ",".join(short for flag, short in FLAGS.items() if r[flag] == 1), axis=1
        ),
    )[["txn_id", "date", "vendor_name", "account_name", "amount", "risk_score", "tests"]]
    print(table.to_string(index=False))


def ask(client, model, df, question):
    try:
        raw = parse_filter(client, model, question)
    except Exception as err:
        print(f"Could not understand the question: {err}")
        return
    f = clean_filter(raw)
    print("\nInterpreted as:", json.dumps(f))
    result, total = run_filter(df, f)
    show(result, total)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="*", help="your question; leave empty for chat mode")
    args = parser.parse_args()

    client, model = get_client_and_model()
    if not model or model.startswith("choose"):
        raise SystemExit("GROQ_MODEL is missing in .env")

    # Imported here because loading the ledger takes a while
    from src.investigator import Investigator

    df = Investigator().df.reset_index()

    if args.question:
        ask(client, model, df, " ".join(args.question))
        return
    print("Ask a question about the ledger (empty line to quit).")
    while True:
        question = input("\n> ").strip()
        if not question:
            break
        ask(client, model, df, question)


if __name__ == "__main__":
    main()