# Activity Log

## 2024-01-15 - Initial commit: UPI Fraud Classifier skeleton
- Created FastAPI backend with `/classify` and `/health` endpoints
- Implemented `HeuristicClassifier` with pluggable `RiskScorer` abstraction
- Added `HeuristicRiskScorer` (placeholder) and `ExternalMLRiskScorer` (stub)
- Risk scoring is swappable via `set_risk_scorer()` method
- Returns both `fraud_flag` (bool) and `risk_score` (float) per transaction

## 2024-01-15 - Expert-designed heuristic rules + reason codes
- Implemented 5 core heuristic rules with additive scoring:
  1. High Amount + Short Interval (>=10K, <60s) → +0.40
  2. First-Time Merchant + High Amount → +0.35
  3. High Velocity (10+ txs in 5min backward window) → +0.30
  4. Midnight / Unusual Hour (00:00-05:00) → +0.25
  5. New Device + New Beneficiary → +0.40
- Sequential evaluation: transactions sorted by timestamp, seen payees/devices tracked
- Fraud threshold lowered to 0.6 (was 0.7) for better sensitivity
- Added `reason_codes` to API response with human-readable rule explanations
- Added `RULE_REASONS` mapping in scorer for clear audit trail
- Updated Pydantic response model to include `reason_codes: List[str]`
- Added 31 comprehensive tests covering all rules, edge cases, and API endpoints
- Fixed timestamp overflow bugs in velocity tests
- Added `httpx==0.24.1` to requirements for API test compatibility