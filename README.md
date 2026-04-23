# UPI Fraud Classifier

A FastAPI-based backend for heuristic classification of UPI taxation fraud transactions.

## Features

- FastAPI backend with automatic OpenAPI documentation
- Heuristic-based fraud scoring (placeholder implementation)
- Returns both fraud flag and risk score
- Batch processing support
- Health check endpoint

## Installation

1. Create virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Running

Start the server:
```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

## API Endpoints

### POST /classify

Classify transactions for fraud risk.

**Request:**
```json
[
  {
    "payer_id": "user123",
    "payee_id": "merchant456",
    "amount": 1000.0,
    "timestamp": "2024-01-01T10:00:00",
    "location": "Mumbai",
    "device_id": "device789",
    "transaction_id": "tx001"
  }
]
```

**Response:**
```json
[
  {
    "fraud_flag": false,
    "risk_score": 0.15,
    "transaction_id": "tx001"
  }
]
```

### GET /health

Health check endpoint.

## Usage

### Example usage:
```python
python example_usage.py
```

### Running tests:
```bash
pytest test_classifier.py -v
```

## Implementation Notes

- The heuristic scoring logic is currently a placeholder
- Fraud threshold is set at 0.7 (can be adjusted)
- Rules need to be implemented in `classifier.py`
- Input validation is handled by Pydantic models