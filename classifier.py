from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
import abc


# ============================================================
# RISK SCORER ABSTRACTION (swappable with external ML model)
# ============================================================

class RiskScorer(abc.ABC):
    """Abstract base class for risk scoring strategies.
    
    Implementations must override score_transaction() to return
    a risk score between 0.0 (no risk) and 1.0 (certain fraud).
    """
    
    @abc.abstractmethod
    def score_transaction(self, transaction: Dict[str, Any]) -> float:
        """Score a single transaction. Returns risk score between 0.0 and 1.0."""
        pass


# ============================================================
# EXPERT-DESIGNED HEURISTIC RISK SCORER
# ============================================================

class HeuristicRiskScorer(RiskScorer):
    """Expert-designed heuristic risk scorer for UPI taxation fraud.
    
    Implements 5 core heuristic rules with additive scoring:
    
    RULE 1: High amount + short time interval
        Trigger: amount >= 10,000 AND another transaction within < 60 seconds
        Weight: +0.35
        
    RULE 2: First-time merchant + high amount
        Trigger: payee_id never seen earlier in this chain AND amount >= 10,000
        Weight: +0.30
        
    RULE 3: High transaction velocity
        Trigger: > 10 transactions within any 5-minute window
        Weight: +0.25
        
    RULE 4: Midnight / unusual hour
        Trigger: transaction timestamp between 00:00 and 05:00 (inclusive start, exclusive end)
        Weight: +0.20
        
    RULE 5: New device paired with new beneficiary
        Trigger: device_id never seen earlier in this chain AND payee_id never seen earlier
        Weight: +0.35
    
    Scoring method: Additive (sum of all triggered rule weights), capped at 1.0.
    Fraud threshold: risk_score > 0.6 (set in HeuristicClassifier)
    
    IMPORTANT: Transactions are evaluated sequentially in timestamp order.
    "First-time" / "new" means "not seen in any earlier transaction within the same chain".
    """
    
    # Rule weights (tuned for additive combination)
    # Recalibrated: 2 strong rules should trigger fraud at threshold 0.6
    RULE_WEIGHTS = {
        "high_amount_short_interval": 0.40,
        "first_time_merchant_high_amount": 0.35,
        "high_velocity": 0.30,
        "midnight_transaction": 0.25,
        "new_device_new_beneficiary": 0.40,
    }
    
    # Thresholds
    HIGH_AMOUNT_THRESHOLD = 10000.0       # ₹10,000
    SHORT_INTERVAL_SECONDS = 60           # < 1 minute
    VELOCITY_WINDOW_MINUTES = 5           # 5 minutes
    VELOCITY_THRESHOLD = 10               # > 10 transactions
    MIDNIGHT_HOUR_START = 0               # 00:00
    MIDNIGHT_HOUR_END = 5                 # 05:00 (exclusive)
    
    def __init__(self):
        self.rules = list(self.RULE_WEIGHTS.keys())
    
    def _parse_timestamp(self, ts_str: str) -> datetime:
        """Parse ISO 8601 timestamp string to datetime object."""
        # Handles both '2026-02-10T12:30:45' and '2026-02-10T12:30:45Z' formats
        ts_str = ts_str.replace('Z', '+00:00')
        try:
            return datetime.fromisoformat(ts_str)
        except ValueError:
            # Fallback for formats without timezone
            return datetime.strptime(ts_str.split('+')[0].split('.')[0], "%Y-%m-%dT%H:%M:%S")
    
    # Human-readable reason code mapping
    RULE_REASONS = {
        "high_amount_short_interval": "High Amount + Short Interval (< 1 min)",
        "first_time_merchant_high_amount": "First-Time Merchant + High Amount (>= 10K)",
        "high_velocity": "High Velocity (10+ transactions in 5 min)",
        "midnight_transaction": "Midnight / Unusual Hour Transaction (00:00-05:00)",
        "new_device_new_beneficiary": "New Device + New Beneficiary",
    }

    def score_transactions(self, transactions: List[Dict[str, Any]]) -> List[float]:
        """Score a chain of transactions from a single payer.
        
        Evaluates transactions sequentially in timestamp order.
        Maintains running sets of seen payees and devices.
        """
        results = self.score_transactions_with_reasons(transactions)
        return [r["score"] for r in results]
    
    def score_transactions_with_reasons(self, transactions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Score transactions and return both scores and triggered reason codes.
        
        Returns list of dicts: {"score": float, "reasons": List[str]}
        """
        if not transactions:
            return []
        
        # Sort transactions by timestamp for sequential evaluation
        sorted_txs = sorted(
            transactions,
            key=lambda tx: self._parse_timestamp(tx["timestamp"])
        )
        
        # Pre-compute timestamps for all transactions
        tx_times = [(tx, self._parse_timestamp(tx["timestamp"])) for tx in sorted_txs]
        
        # Track seen entities across the chain (sequential)
        seen_payees: set = set()
        seen_devices: set = set()
        
        results = []
        
        for idx, (tx, tx_time) in enumerate(tx_times):
            score = 0.0
            reasons: List[str] = []
            
            # ---- RULE 1: High amount + short interval ----
            if tx["amount"] >= self.HIGH_AMOUNT_THRESHOLD:
                # Check if any other transaction within SHORT_INTERVAL_SECONDS
                has_nearby_tx = False
                for other_idx, (_, other_time) in enumerate(tx_times):
                    if other_idx != idx:
                        diff = abs((tx_time - other_time).total_seconds())
                        if diff < self.SHORT_INTERVAL_SECONDS:
                            has_nearby_tx = True
                            break
                if has_nearby_tx:
                    score += self.RULE_WEIGHTS["high_amount_short_interval"]
                    reasons.append(self.RULE_REASONS["high_amount_short_interval"])
            
            # ---- RULE 2: First-time merchant + high amount ----
            if tx["payee_id"] not in seen_payees and tx["amount"] >= self.HIGH_AMOUNT_THRESHOLD:
                score += self.RULE_WEIGHTS["first_time_merchant_high_amount"]
                reasons.append(self.RULE_REASONS["first_time_merchant_high_amount"])
            
            # ---- RULE 3: High transaction velocity ----
            # Sequential: count only past transactions within backward 5-min window
            window = timedelta(minutes=self.VELOCITY_WINDOW_MINUTES)
            count_in_window = sum(
                1 for _, t in tx_times[:idx]  # only earlier transactions (sequential)
                if 0 < (tx_time - t).total_seconds() <= window.total_seconds()
            )
            if count_in_window > self.VELOCITY_THRESHOLD:
                score += self.RULE_WEIGHTS["high_velocity"]
                reasons.append(self.RULE_REASONS["high_velocity"])
            
            # ---- RULE 4: Midnight / unusual hour ----
            if self.MIDNIGHT_HOUR_START <= tx_time.hour < self.MIDNIGHT_HOUR_END:
                score += self.RULE_WEIGHTS["midnight_transaction"]
                reasons.append(self.RULE_REASONS["midnight_transaction"])
            
            # ---- RULE 5: New device + new beneficiary ----
            if tx["device_id"] not in seen_devices and tx["payee_id"] not in seen_payees:
                score += self.RULE_WEIGHTS["new_device_new_beneficiary"]
                reasons.append(self.RULE_REASONS["new_device_new_beneficiary"])
            
            # Cap score at 1.0
            results.append({"score": min(score, 1.0), "reasons": reasons})
            
            # Update seen sets AFTER scoring (sequential semantics)
            seen_payees.add(tx["payee_id"])
            seen_devices.add(tx["device_id"])
        
        return results
    
    def score_transaction(self, transaction: Dict[str, Any]) -> float:
        """Score a single transaction in isolation.
        
        Note: This method is provided for API compatibility but cannot
        evaluate chain-dependent rules (2, 3, 5) correctly without context.
        Use score_transactions() for full chain analysis.
        """
        score = 0.0
        tx_time = self._parse_timestamp(transaction["timestamp"])
        
        # Only rule 1 (partial) and rule 4 can be evaluated in isolation
        if transaction["amount"] >= self.HIGH_AMOUNT_THRESHOLD:
            # Cannot check interval without chain context
            pass
        
        if self.MIDNIGHT_HOUR_START <= tx_time.hour < self.MIDNIGHT_HOUR_END:
            score += self.RULE_WEIGHTS["midnight_transaction"]
        
        return min(score, 1.0)


# ============================================================
# EXTERNAL ML RISK SCORER (placeholder for future integration)
# ============================================================

class ExternalMLRiskScorer(RiskScorer):
    """Wrapper for external ML model risk scoring.
    
    TODO: Implement actual API call to external ML service.
    For now, returns a neutral placeholder score.
    """
    
    def __init__(self, model_endpoint: str, api_key: Optional[str] = None):
        self.model_endpoint = model_endpoint
        self.api_key = api_key
    
    def score_transaction(self, transaction: Dict[str, Any]) -> float:
        """Score transaction using external ML model."""
        # TODO: Replace with actual API call
        return 0.5


# ============================================================
# MAIN CLASSIFIER
# ============================================================

class HeuristicClassifier:
    """Main classifier that orchestrates risk scoring.
    
    Usage:
        classifier = HeuristicClassifier()  # Uses HeuristicRiskScorer by default
        
        # Swap to external ML model:
        ml_scorer = ExternalMLRiskScorer(endpoint="https://...")
        classifier.set_risk_scorer(ml_scorer)
        
        # Classify a chain of transactions:
        results = classifier.classify_transactions(transactions)
    """
    
    FRAUD_THRESHOLD = 0.6  # Risk score > 0.6 = fraud
    
    def __init__(self, risk_scorer: Optional[RiskScorer] = None):
        """
        Initialize classifier with optional risk scorer.
        If no scorer provided, uses default heuristic scorer.
        """
        self.risk_scorer = risk_scorer or HeuristicRiskScorer()
    
    def set_risk_scorer(self, scorer: RiskScorer):
        """Replace the current risk scorer with a new one."""
        self.risk_scorer = scorer
    
    def classify_transaction(self, transaction: Dict[str, Any]) -> Dict[str, Any]:
        """
        Classifies a single transaction and returns both fraud flag and risk score.
        
        Note: Chain-dependent rules may not fire correctly when using this method.
        Use classify_transactions() for full chain analysis.
        """
        risk_score = self.risk_scorer.score_transaction(transaction)
        is_fraud = risk_score > self.FRAUD_THRESHOLD
        
        return {
            "fraud_flag": is_fraud,
            "risk_score": round(risk_score, 4),
            "reason_codes": [],
            "transaction_id": transaction.get("transaction_id", "unknown")
        }
    
    def classify_transactions(self, transactions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Classifies a chain of transactions from a single payer.
        
        Transactions are evaluated sequentially in timestamp order.
        Returns fraud flag, risk score, and reason codes for each transaction.
        """
        # Use batch scoring for heuristic scorer to enable chain-dependent rules
        if isinstance(self.risk_scorer, HeuristicRiskScorer):
            scored_results = self.risk_scorer.score_transactions_with_reasons(transactions)
            
            # Sort transactions by timestamp to align with scores
            sorted_txs = sorted(
                transactions,
                key=lambda tx: self.risk_scorer._parse_timestamp(tx["timestamp"])
            )
            
            results = []
            for tx, scored in zip(sorted_txs, scored_results):
                score = scored["score"]
                reasons = scored["reasons"]
                is_fraud = score > self.FRAUD_THRESHOLD
                results.append({
                    "fraud_flag": is_fraud,
                    "risk_score": round(score, 4),
                    "reason_codes": reasons,
                    "transaction_id": tx.get("transaction_id", "unknown")
                })
            return results
        else:
            # For non-heuristic scorers, fall back to individual scoring
            return [self.classify_transaction(tx) for tx in transactions]