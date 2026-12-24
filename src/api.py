import os
import threading
from datetime import datetime, timezone
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, text

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///data/results.db")
engine = create_engine(DATABASE_URL)

TEST_NAMES = {
    "flag_weekend": "weekend",
    "flag_round_amount": "round",
    "flag_split_invoice": "split",
    "flag_dup_vendor": "dup_vendor",
    "flag_benford_vendor": "benford",
    "flag_iforest": "iforest",
}
# The ground-truth columns (truth_*) are deliberately NOT in this list
PUBLIC_COLUMNS = (
    "txn_id, posting_date, vendor_id, vendor_name, invoice_no, account_code, "
    "account_name, amount, posted_by, risk_score, " + ", ".join(TEST_NAMES)
)
SORTS = {
    "risk": "risk_score DESC, amount DESC",
    "amount": "amount DESC",
    "date": "posting_date DESC",
}
DATE_PATTERN = r"^\d{4}-\d{2}-\d{2}$"

app = FastAPI(title="AuditPilot API", version="0.1.0")


class Transaction(BaseModel):
    txn_id: int
    posting_date: str
    vendor_id: str
    vendor_name: str
    invoice_no: str
    account_code: str
    account_name: str
    amount: float
    posted_by: str
    risk_score: int
    tests: List[str]


class TransactionPage(BaseModel):
    total: int
    limit: int
    offset: int
    items: List[Transaction]


def to_transaction(row) -> Transaction:
    data = dict(row._mapping)
    tests = [name for flag, name in TEST_NAMES.items() if data.pop(flag) == 1]
    return Transaction(**data, tests=tests)


@app.get("/api/health")
def health():
    with engine.connect() as conn:
        n = conn.execute(text("SELECT COUNT(*) FROM flagged_transactions")).scalar()
    return {"status": "ok", "flagged_transactions": n}


@app.get("/api/transactions", response_model=TransactionPage)
def list_transactions(
    min_risk: int = Query(0, ge=0, le=6),
    vendor_id: Optional[str] = None,
    date_from: Optional[str] = Query(None, pattern=DATE_PATTERN),
    date_to: Optional[str] = Query(None, pattern=DATE_PATTERN),
    sort: str = Query("risk", pattern="^(risk|amount|date)$"),
    limit: int = Query(25, ge=1, le=100),
    offset: int = Query(0, ge=0),
):
    where, params = ["risk_score >= :min_risk"], {"min_risk": min_risk}
    if vendor_id:
        where.append("UPPER(vendor_id) = :vendor_id")
        params["vendor_id"] = vendor_id.upper()
    if date_from:
        where.append("posting_date >= :date_from")
        params["date_from"] = date_from
    if date_to:
        where.append("posting_date <= :date_to")
        params["date_to"] = date_to
    clause = " AND ".join(where)

    with engine.connect() as conn:
        total = conn.execute(
            text(f"SELECT COUNT(*) FROM flagged_transactions WHERE {clause}"), params
        ).scalar()
        rows = conn.execute(
            text(
                f"SELECT {PUBLIC_COLUMNS} FROM flagged_transactions WHERE {clause} "
                f"ORDER BY {SORTS[sort]} LIMIT :limit OFFSET :offset"
            ),
            {**params, "limit": limit, "offset": offset},
        ).all()

    return TransactionPage(
        total=total, limit=limit, offset=offset, items=[to_transaction(r) for r in rows]
    )


@app.get("/api/transactions/{txn_id}", response_model=Transaction)
def get_transaction(txn_id: int):
    with engine.connect() as conn:
        row = conn.execute(
            text(f"SELECT {PUBLIC_COLUMNS} FROM flagged_transactions WHERE txn_id = :t"),
            {"t": txn_id},
        ).first()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Transaction {txn_id} is not in the flagged list")
    return to_transaction(row)

# ---------- Agents: evidence, working papers, chat query ----------

_services = {}
_lock = threading.Lock()


def get_services():
    """Load the heavy pieces (ledger, embedding model, LLM client) once, on first use."""
    with _lock:
        if not _services:
            try:
                from src.investigator import Investigator
                from src.policy_retriever import PolicyRetriever
                from src.writer import WorkpaperWriter

                inv = Investigator()
                _services.update(
                    inv=inv,
                    retriever=PolicyRetriever(),
                    writer=WorkpaperWriter(),
                    ledger=inv.df.reset_index(),
                )
            except SystemExit as err:  # missing API key or model in .env
                raise HTTPException(status_code=503, detail=str(err))
    return _services


class WorkPaper(BaseModel):
    txn_id: int
    body: str
    created_at: str
    warnings: List[str] = []


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=300)


def stored_workpaper(txn_id: int):
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT txn_id, body, created_at FROM working_papers WHERE txn_id = :t"),
            {"t": txn_id},
        ).first()


@app.get("/api/transactions/{txn_id}/evidence")
def get_evidence(txn_id: int):
    s = get_services()
    try:
        evidence = s["inv"].investigate(txn_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Transaction {txn_id} not found")
    return {"evidence": evidence, "policies": s["retriever"].retrieve(evidence)}


@app.get("/api/transactions/{txn_id}/workpaper", response_model=WorkPaper)
def read_workpaper(txn_id: int):
    row = stored_workpaper(txn_id)
    if row is None:
        raise HTTPException(
            status_code=404, detail="No working paper yet. POST to this address to generate one."
        )
    return WorkPaper(txn_id=row[0], body=row[1], created_at=row[2])


@app.post("/api/transactions/{txn_id}/workpaper", response_model=WorkPaper)
def create_workpaper(txn_id: int, refresh: bool = False):
    if not refresh:
        row = stored_workpaper(txn_id)
        if row is not None:
            return WorkPaper(txn_id=row[0], body=row[1], created_at=row[2])

    s = get_services()
    try:
        evidence = s["inv"].investigate(txn_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Transaction {txn_id} not found")
    policies = s["retriever"].retrieve(evidence)

    try:
        body, invented = s["writer"].write(evidence, policies)
    except Exception as err:
        raise HTTPException(status_code=502, detail=f"The language model call failed: {err}")

    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM working_papers WHERE txn_id = :t"), {"t": txn_id})
        conn.execute(
            text("INSERT INTO working_papers (txn_id, body, created_at) VALUES (:t, :b, :c)"),
            {"t": txn_id, "b": body, "c": created_at},
        )
    warnings = [f"The model cited policies that were not retrieved: {invented}"] if invented else []
    return WorkPaper(txn_id=txn_id, body=body, created_at=created_at, warnings=warnings)


@app.post("/api/query")
def run_query(request: QueryRequest):
    from src.nl_query import FLAGS, clean_filter, parse_filter, run_filter
    from src.writer import get_client_and_model

    s = get_services()
    try:
        client, model = get_client_and_model()
    except SystemExit as err:
        raise HTTPException(status_code=503, detail=str(err))
    if not model or model.startswith("choose"):
        raise HTTPException(status_code=503, detail="GROQ_MODEL is missing in .env")

    try:
        raw = parse_filter(client, model, request.question)
    except Exception as err:
        raise HTTPException(status_code=422, detail=f"Could not understand the question: {err}")

    interpreted = clean_filter(raw)
    result, total = run_filter(s["ledger"], interpreted)
    items = [
        {
            "txn_id": int(r["txn_id"]),
            "posting_date": r["posting_date"].strftime("%Y-%m-%d"),
            "vendor_name": r["vendor_name"],
            "account_name": r["account_name"],
            "amount": float(r["amount"]),
            "risk_score": int(r["risk_score"]),
            "tests": [name for flag, name in FLAGS.items() if r[flag] == 1],
        }
        for _, r in result.iterrows()
    ]
    return {"interpreted_as": interpreted, "total": total, "items": items}