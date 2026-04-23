# Activity Log

## 2024-01-15 - Initial commit: UPI Fraud Classifier skeleton
- Created FastAPI backend with `/classify` and `/health` endpoints
- Implemented `HeuristicClassifier` with pluggable `RiskScorer` abstraction
- Added `HeuristicRiskScorer` (placeholder) and `ExternalMLRiskScorer` (stub)
- Risk scoring is swappable via `set_risk_scorer()` method
- Returns both `fraud_flag` (bool) and `risk_score` (0.0-1.0) per transaction