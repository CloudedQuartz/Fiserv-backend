from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from typing import List, Dict, Any
import json
from classifier import HeuristicClassifier

app = FastAPI(title="UPI Fraud Classifier", version="1.0.0")

classifier = HeuristicClassifier()


class Transaction(BaseModel):
    """Single UPI transaction from a payer.
    
    Input Constraints:
    - payer_id: string, UPI ID or phone number of the payer
    - payee_id: string, Merchant ID or UPI handle of the recipient
    - amount: float, transaction amount in INR (must be >= 0)
    - timestamp: ISO 8601 string, format 'YYYY-MM-DDTHH:MM:SS' (assumed IST)
    - location: string, city or region name (e.g., 'Delhi', 'Mumbai')
    - device_id: string, unique identifier of the device used
    - transaction_id: optional string, unique identifier for this transaction
    
    Important:
    - The POST body accepts either a JSON ARRAY or JSONL (one object per line)
    - All transactions in a single request should share the same payer_id
      (they represent a transaction chain from one user)
    - Transactions are evaluated sequentially in timestamp order
    - "First-time" / "new" merchant or device means "not seen in any earlier
      transaction within the same chain"
    """
    payer_id: str = Field(..., description="UPI ID or phone number of the payer")
    payee_id: str = Field(..., description="Merchant ID or UPI handle of the recipient")
    amount: float = Field(..., ge=0, description="Transaction amount in INR")
    timestamp: str = Field(..., description="ISO 8601 timestamp, e.g. '2026-02-10T12:30:45'")
    location: str = Field(..., description="City or region name")
    device_id: str = Field(..., description="Unique device identifier")
    transaction_id: str = Field("", description="Optional unique transaction identifier")


class ClassificationResponse(BaseModel):
    """Classification result for a single transaction.

    - fraud_flag: True if risk_score > 0.6 (fraud threshold)
    - risk_score: float between 0.0 and 1.0, additive combination of triggered rules
    - reason_codes: list of human-readable strings explaining which rules fired
    - transaction_id: echoes the input transaction_id (or 'unknown' if not provided)

    Possible reason codes:
    - "High Amount + Short Interval (< 1 min)"
    - "First-Time Merchant + High Amount (>= 10K)"
    - "High Velocity (10+ transactions in 5 min)"
    - "Midnight / Unusual Hour Transaction (00:00-05:00)"
    - "New Device + New Beneficiary"
    """
    fraud_flag: bool = Field(..., description="True if transaction is flagged as fraudulent")
    risk_score: float = Field(..., ge=0.0, le=1.0, description="Risk score between 0.0 and 1.0")
    reason_codes: List[str] = Field(..., description="List of triggered heuristic rule explanations")
    transaction_id: str = Field(..., description="Transaction identifier")


@app.post("/classify", response_model=List[ClassificationResponse])
async def classify_transactions(request: Request):
    """Classifies a batch of transactions for UPI taxation fraud.
    
    Accepts either:
    - JSON array: [{...}, {...}]
    - JSONL: one JSON object per line (e.g., from datagen.py)
    
    All transactions should be from the same payer (transaction chain).
    
    Returns both fraud flag and risk score for each transaction.
    Transactions are evaluated sequentially in timestamp order.
    """
    try:
        body = await request.body()
        body_text = body.decode("utf-8").strip()
        
        if not body_text:
            raise HTTPException(status_code=400, detail="Empty request body")
        
        # Detect format: JSON array starts with '[', JSONL does not
        if body_text.lstrip().startswith("["):
            # Parse as JSON array
            transaction_dicts = json.loads(body_text)
            if not isinstance(transaction_dicts, list):
                raise HTTPException(status_code=400, detail="JSON array expected")
        else:
            # Parse as JSONL (one JSON object per line)
            transaction_dicts = []
            for line_num, line in enumerate(body_text.splitlines(), 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    tx = json.loads(line)
                    transaction_dicts.append(tx)
                except json.JSONDecodeError as e:
                    raise HTTPException(
                        status_code=400, 
                        detail=f"Invalid JSON at line {line_num}: {str(e)}"
                    )
        
        # Validate each transaction has required fields using Pydantic
        validated = []
        for idx, tx in enumerate(transaction_dicts):
            try:
                validated.append(Transaction(**tx).model_dump())
            except Exception as e:
                raise HTTPException(
                    status_code=422,
                    detail=f"Validation error at transaction {idx}: {str(e)}"
                )
        
        # Classify transactions
        results = classifier.classify_transactions(validated)
        
        return [ClassificationResponse(**result) for result in results]
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Classification failed: {str(e)}")


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "UPI Fraud Classifier"}