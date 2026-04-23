from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any
from classifier import HeuristicClassifier

app = FastAPI(title="UPI Fraud Classifier", version="1.0.0")

classifier = HeuristicClassifier()


class Transaction(BaseModel):
    payer_id: str
    payee_id: str
    amount: float
    timestamp: str
    location: str
    device_id: str
    transaction_id: str = ""


class ClassificationResponse(BaseModel):
    fraud_flag: bool
    risk_score: float
    transaction_id: str


@app.post("/classify", response_model=List[ClassificationResponse])
async def classify_transactions(transactions: List[Transaction]):
    """
    Classifies a batch of transactions for UPI taxation fraud.
    Returns both fraud flag and risk score for each transaction.
    """
    try:
        # Convert Pydantic models to dictionaries
        transaction_dicts = [tx.model_dump() for tx in transactions]
        
        # Classify transactions
        results = classifier.classify_transactions(transaction_dicts)
        
        return [ClassificationResponse(**result) for result in results]
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Classification failed: {str(e)}")


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "UPI Fraud Classifier"}