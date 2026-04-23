# UPI Fraud Classifier

A FastAPI-based backend for heuristic classification of UPI taxation fraud transactions.

## Features

- **FastAPI** backend with automatic OpenAPI documentation
- **Expert-designed heuristic scoring** with 5 core rules
- **Additive scoring** with human-readable `reason_codes`
- **Swappable risk scorer** (heuristic or external ML model)
- **In-memory sequential evaluation** of transaction chains
- **Batch processing** support
- **Health check** endpoint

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

**Request Body:**
Accepts either a **JSON array** or **JSONL** (one JSON object per line). All transactions should be from the same payer (a transaction chain).

**Format 1: JSON Array**
```json
[
  {
    "payer_id": "9988776655",
    "payee_id": "MERCHANT121",
    "amount": 9500,
    "timestamp": "2026-02-10T12:30:45",
    "location": "Delhi",
    "device_id": "ABC123",
    "transaction_id": "tx001"
  }
]
```

**Format 2: JSONL (one object per line)**
```jsonl
{"payer_id": "9988776655", "payee_id": "MERCHANT121", "amount": 9500, "timestamp": "2026-02-10T12:30:45", "location": "Delhi", "device_id": "ABC123", "transaction_id": "tx001"}
{"payer_id": "9988776655", "payee_id": "MERCHANT122", "amount": 15000, "timestamp": "2026-02-10T12:31:15", "location": "Delhi", "device_id": "ABC123", "transaction_id": "tx002"}
```

The API auto-detects the format based on whether the body starts with `[` (JSON array) or not (JSONL).

**Input Constraints:**

| Field | Type | Constraints |
|-------|------|-------------|
| `payer_id` | string | UPI ID or phone number of the payer |
| `payee_id` | string | Merchant ID or UPI handle of the recipient |
| `amount` | float | Transaction amount in INR (must be >= 0) |
| `timestamp` | ISO 8601 string | Format: `YYYY-MM-DDTHH:MM:SS`, assumed IST |
| `location` | string | City or region name (e.g., `Delhi`, `Mumbai`) |
| `device_id` | string | Unique device identifier |
| `transaction_id` | string | Optional unique identifier per transaction |

**Important:**
- The POST body accepts either a **JSON array** or **JSONL** (one object per line)
- All transactions in a single request should share the same `payer_id`
  (they represent a transaction chain from one user)
- Transactions are evaluated **sequentially in timestamp order**
- "First-time" / "new" merchant or device means "not seen in any earlier
  transaction within the same chain"

**Response:**
```json
[
  {
    "fraud_flag": true,
    "risk_score": 0.75,
    "reason_codes": [
      "First-Time Merchant + High Amount (>= 10K)",
      "New Device + New Beneficiary"
    ],
    "transaction_id": "tx001"
  }
]
```

**Response Fields:**
- `fraud_flag` (bool): True if `risk_score > 0.6`
- `risk_score` (float): Between 0.0 and 1.0, additive combination of triggered rules
- `reason_codes` (List[str]): Human-readable explanations of which rules fired
- `transaction_id` (str): Echoes the input transaction_id

**Possible Reason Codes:**
- `"High Amount + Short Interval (< 1 min)"`
- `"First-Time Merchant + High Amount (>= 10K)"`
- `"High Velocity (10+ transactions in 5 min)"`
- `"Midnight / Unusual Hour Transaction (00:00-05:00)"`
- `"New Device + New Beneficiary"`

### GET /health

Health check endpoint.

```json
{"status": "healthy", "service": "UPI Fraud Classifier"}
```

## Heuristic Rules

The classifier implements 5 expert-designed rules with additive scoring:

| Rule | Trigger | Weight |
|------|---------|--------|
| **High Amount + Short Interval** | amount >= ₹10,000 AND another tx within < 60 seconds | +0.40 |
| **First-Time Merchant + High Amount** | payee_id never seen earlier AND amount >= ₹10,000 | +0.35 |
| **High Velocity** | > 10 past transactions within backward 5-minute window | +0.30 |
| **Midnight / Unusual Hour** | Transaction timestamp between 00:00 and 05:00 | +0.25 |
| **New Device + New Beneficiary** | device_id never seen earlier AND payee_id never seen earlier | +0.40 |

- **Scoring method**: Additive (sum of triggered rule weights), capped at 1.0
- **Fraud threshold**: `risk_score > 0.6`
- **Sequential evaluation**: Transactions are sorted by timestamp and evaluated in order

## Swappable Risk Scorer

The classifier supports swapping the internal heuristic scorer for an external ML model:

```python
from classifier import HeuristicClassifier, ExternalMLRiskScorer

classifier = HeuristicClassifier()

# Swap to external ML scorer
ml_scorer = ExternalMLRiskScorer(
    model_endpoint="https://api.ml-model.com/score",
    api_key="your-api-key-here"
)
classifier.set_risk_scorer(ml_scorer)
```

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

- The heuristic scoring logic is fully implemented with 5 rules
- Fraud threshold is set at 0.6 (can be adjusted in `HeuristicClassifier`)
- Input validation is handled by Pydantic models
- Reason codes are returned for every transaction to aid debugging and auditing