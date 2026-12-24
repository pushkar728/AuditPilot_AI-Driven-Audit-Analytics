import os
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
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