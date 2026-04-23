from classifier import HeuristicClassifier, HeuristicRiskScorer, ExternalMLRiskScorer


def demonstrate_swapping():
    """Demonstrate swapping risk scorers."""
    
    # Initialize with default heuristic scorer
    classifier = HeuristicClassifier()
    
    # Test with heuristic scorer
    test_transaction = {
        "payer_id": "user123",
        "payee_id": "merchant456",
        "amount": 1000.0,
        "timestamp": "2024-01-01T10:00:00",
        "location": "Mumbai",
        "device_id": "device789",
        "transaction_id": "tx001"
    }
    
    result = classifier.classify_transaction(test_transaction)
    print(f"Heuristic scorer: {result}")
    
    # Swap to external ML scorer
    ml_scorer = ExternalMLRiskScorer(
        model_endpoint="https://api.ml-model.com/score",
        api_key="your-api-key-here"
    )
    
    classifier.set_risk_scorer(ml_scorer)
    
    result_ml = classifier.classify_transaction(test_transaction)
    print(f"ML scorer: {result_ml}")
    
    # You can also create a custom scorer
    class CustomRiskScorer:
        def score_transaction(self, transaction):
            # Custom logic here
            return 0.8 if transaction["amount"] > 10000 else 0.1
    
    custom_scorer = CustomRiskScorer()
    classifier.set_risk_scorer(custom_scorer)
    
    result_custom = classifier.classify_transaction(test_transaction)
    print(f"Custom scorer: {result_custom}")


if __name__ == "__main__":
    demonstrate_swapping()