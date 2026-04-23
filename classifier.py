from typing import List, Dict, Any, Callable, Optional
from datetime import datetime
import json
import abc


class RiskScorer(abc.ABC):
    """Abstract base class for risk scoring strategies."""
    
    @abc.abstractmethod
    def score_transaction(self, transaction: Dict[str, Any]) -> float:
        """Score a single transaction. Returns risk score between 0.0 and 1.0."""
        pass


class HeuristicRiskScorer(RiskScorer):
    """Default heuristic-based risk scorer."""
    
    def __init__(self):
        self.rules = []
    
    def score_transaction(self, transaction: Dict[str, Any]) -> float:
        """
        Placeholder heuristic scoring logic.
        Returns a risk score between 0.0 and 1.0.
        """
        # Placeholder implementation - will be replaced with actual rules
        score = 0.0
        
        # TODO: Implement actual heuristic rules
        # Example rules to consider:
        # - Unusual transaction amounts
        # - Suspicious location patterns
        # - Device ID mismatches
        # - Time-based anomalies
        # - Frequency patterns
        
        return score


class ExternalMLRiskScorer(RiskScorer):
    """Wrapper for external ML model risk scoring."""
    
    def __init__(self, model_endpoint: str, api_key: Optional[str] = None):
        self.model_endpoint = model_endpoint
        self.api_key = api_key
    
    def score_transaction(self, transaction: Dict[str, Any]) -> float:
        """
        Score transaction using external ML model.
        """
        # TODO: Implement actual API call to external ML service
        # For now, return placeholder
        return 0.5


class HeuristicClassifier:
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
        """
        risk_score = self.score_transaction(transaction)
        is_fraud = risk_score > 0.7  # Threshold can be adjusted
        
        return {
            "fraud_flag": is_fraud,
            "risk_score": round(risk_score, 4),
            "transaction_id": transaction.get("transaction_id", "unknown")
        }
    
    def classify_transactions(self, transactions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Classifies multiple transactions.
        """
        return [self.classify_transaction(tx) for tx in transactions]