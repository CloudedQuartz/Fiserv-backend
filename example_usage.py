#!/usr/bin/env python3

from classifier import HeuristicClassifier

def main():
    """Example usage of the heuristic classifier."""
    classifier = HeuristicClassifier()
    
    # Example transaction data
    test_transaction = {
        "payer_id": "user123",
        "payee_id": "merchant456", 
        "amount": 1000.0,
        "timestamp": "2024-01-01T10:00:00",
        "location": "Mumbai",
        "device_id": "device789",
        "transaction_id": "tx001"
    }
    
    # Classify the transaction
    result = classifier.classify_transaction(test_transaction)
    
    print(f"Transaction ID: {result['transaction_id']}")
    print(f"Fraud Flag: {result['fraud_flag']}")
    print(f"Risk Score: {result['risk_score']}")
    
    # Test multiple transactions
    transactions = [
        test_transaction,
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
    
    print("\n--- Batch Classification ---")
    batch_results = classifier.classify_transactions(transactions)
    for result in batch_results:
        print(f"TX {result['transaction_id']}: Fraud={result['fraud_flag']}, Score={result['risk_score']}")

if __name__ == "__main__":
    main()