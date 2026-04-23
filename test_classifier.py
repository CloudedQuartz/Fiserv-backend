import pytest
from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

def test_health_check():
    """Test the health check endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy", "service": "UPI Fraud Classifier"}

def test_classify_transactions():
    """Test the classification endpoint."""
    test_transactions = [
        {
            "payer_id": "user123",
            "payee_id": "merchant456",
            "amount": 1000.0,
            "timestamp": "2024-01-01T10:00:00",
            "location": "Mumbai",
            "device_id": "device789",
            "transaction_id": "tx001"
        },
        {
            "payer_id": "user789", 
            "payee_id": "merchant012",
            "amount": 50000.0,
            "timestamp": "2024-01-01T02:00:00",
            "location": "Delhi",
            "device_id": "device345",
            "transaction_id": "tx002"
        }
    ]
    
    response = client.post("/classify", json=test_transactions)
    assert response.status_code == 200
    
    results = response.json()
    assert len(results) == 2
    
    # Check response structure
    for result in results:
        assert "fraud_flag" in result
        assert "risk_score" in result
        assert "transaction_id" in result
        assert isinstance(result["fraud_flag"], bool)
        assert isinstance(result["risk_score"], float)
        assert 0.0 <= result["risk_score"] <= 1.0