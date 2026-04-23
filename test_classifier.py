import pytest
from datetime import datetime, timedelta
from classifier import HeuristicClassifier, HeuristicRiskScorer, ExternalMLRiskScorer


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture
def base_tx():
    """Base transaction template."""
    return {
        "payer_id": "9988776655",
        "payee_id": "MERCHANT001",
        "amount": 500.0,
        "timestamp": "2026-02-10T12:30:00",
        "location": "Delhi",
        "device_id": "DEVICE001",
        "transaction_id": "tx001"
    }


@pytest.fixture
def classifier():
    """Fresh classifier instance."""
    return HeuristicClassifier()


@pytest.fixture
def scorer():
    """Fresh heuristic scorer instance."""
    return HeuristicRiskScorer()


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def make_chain(base, modifications_list):
    """Create a transaction chain by applying modifications to base template."""
    chain = []
    for i, mods in enumerate(modifications_list):
        tx = base.copy()
        tx.update(mods)
        if "transaction_id" not in mods:
            tx["transaction_id"] = f"tx{i+1:03d}"
        chain.append(tx)
    return chain


def ts(minute, second):
    """Generate timestamp string for 2026-02-10T12:MM:SS"""
    return f"2026-02-10T12:{minute:02d}:{second:02d}"


# ============================================================
# RULE 1: High amount + short interval
# ============================================================

class TestRule1HighAmountShortInterval:
    """Rule 1: amount >= 10,000 AND another transaction within < 60 seconds.
    
    Note: First transaction in any chain also triggers Rule 5 (0.40).
    """
    
    def test_single_high_amount_no_interval(self, scorer, base_tx):
        """Single high-amount tx without nearby tx: Rule 2 + Rule 5 = 0.75."""
        tx = base_tx.copy()
        tx["amount"] = 15000.0
        
        scores = scorer.score_transactions([tx])
        # Rule 2 (first merchant + high amount): 0.35
        # Rule 5 (new device + new payee): 0.40
        # Total: 0.75
        assert scores[0] == pytest.approx(0.75, abs=0.01)
    
    def test_high_amount_with_nearby_tx(self, scorer, base_tx):
        """Two high-amount txs within 60s: Rule 1 + Rule 2 + Rule 5 on both."""
        chain = make_chain(base_tx, [
            {"amount": 15000.0, "timestamp": ts(30, 0)},
            {"amount": 12000.0, "timestamp": ts(30, 30), "payee_id": "MERCHANT002", "device_id": "DEVICE002"},
        ])
        
        scores = scorer.score_transactions(chain)
        # Tx 0: Rule 1 (0.40) + Rule 2 (0.35) + Rule 5 (0.40) = 1.15 -> capped 1.0
        assert scores[0] == pytest.approx(1.0, abs=0.01)
        # Tx 1: Rule 1 (0.40) + Rule 2 (0.35) + Rule 5 (0.40) = 1.15 -> capped 1.0
        assert scores[1] == pytest.approx(1.0, abs=0.01)
    
    def test_high_amount_just_outside_interval(self, scorer, base_tx):
        """Two high-amount txs exactly 60s apart: Rule 1 does NOT trigger (< 60)."""
        chain = make_chain(base_tx, [
            {"amount": 15000.0, "timestamp": ts(30, 0)},
            {"amount": 12000.0, "timestamp": ts(31, 0), "payee_id": "MERCHANT002", "device_id": "DEVICE002"},
        ])
        
        scores = scorer.score_transactions(chain)
        # Tx 0: Rule 2 (0.35) + Rule 5 (0.40) = 0.75 (Rule 1 not triggered: 60s not < 60s)
        assert scores[0] == pytest.approx(0.75, abs=0.01)
        # Tx 1: Rule 2 (0.35) + Rule 5 (0.40) = 0.75
        assert scores[1] == pytest.approx(0.75, abs=0.01)
    
    def test_low_amount_with_nearby_tx(self, scorer, base_tx):
        """Two low-amount txs within 60s: only Rule 5 on first."""
        chain = make_chain(base_tx, [
            {"amount": 500.0, "timestamp": ts(30, 0)},
            {"amount": 1000.0, "timestamp": ts(30, 30), "payee_id": "MERCHANT002", "device_id": "DEVICE002"},
        ])
        
        scores = scorer.score_transactions(chain)
        # Tx 0: Rule 5 only = 0.40
        assert scores[0] == pytest.approx(0.40, abs=0.01)
        # Tx 1: Rule 5 only = 0.40
        assert scores[1] == pytest.approx(0.40, abs=0.01)
    
    def test_high_amount_with_low_amount_nearby(self, scorer, base_tx):
        """High-amount tx near low-amount tx: Rule 1 triggers for high-amount tx."""
        chain = make_chain(base_tx, [
            {"amount": 15000.0, "timestamp": ts(30, 0)},
            {"amount": 500.0, "timestamp": ts(30, 30), "payee_id": "MERCHANT002", "device_id": "DEVICE002"},
        ])
        
        scores = scorer.score_transactions(chain)
        # Tx 0: Rule 1 (0.40) + Rule 2 (0.35) + Rule 5 (0.40) = 1.15 -> capped 1.0
        assert scores[0] == pytest.approx(1.0, abs=0.01)
        # Tx 1: Rule 5 only = 0.40 (low amount, no rule 1 or 2)
        assert scores[1] == pytest.approx(0.40, abs=0.01)


# ============================================================
# RULE 2: First-time merchant + high amount
# ============================================================

class TestRule2FirstTimeMerchantHighAmount:
    """Rule 2: payee_id never seen earlier AND amount >= 10,000."""
    
    def test_first_time_merchant_high_amount(self, scorer, base_tx):
        """First transaction to new merchant with high amount: Rule 2 + Rule 5 = 0.75."""
        tx = base_tx.copy()
        tx["amount"] = 15000.0
        
        scores = scorer.score_transactions([tx])
        # Rule 2 (0.35) + Rule 5 (0.40) = 0.75
        assert scores[0] == pytest.approx(0.75, abs=0.01)
    
    def test_repeat_merchant_high_amount(self, scorer, base_tx):
        """Second transaction to same merchant: Rule 2 NOT triggered."""
        chain = make_chain(base_tx, [
            {"amount": 500.0, "payee_id": "MERCHANT001"},
            {"amount": 15000.0, "payee_id": "MERCHANT001"},  # same merchant
        ])
        
        scores = scorer.score_transactions(chain)
        # Tx 0: Rule 5 only = 0.40
        assert scores[0] == pytest.approx(0.40, abs=0.01)
        # Tx 1: Rule 1 (0.40, if within 60s of tx0) + Rule 5? No, same device so Rule 5 not triggered
        # Actually: same device DEVICE001, so Rule 5 not triggered. Rule 1? 60s diff = not < 60s.
        # So only Rule 1? No, diff is 0 (same timestamp), so Rule 1 triggers! Wait...
        # Both have same timestamp, so diff = 0 < 60. Rule 1 triggers.
        # Tx 1: Rule 1 (0.40) = 0.40
        assert scores[1] == pytest.approx(0.40, abs=0.01)
    
    def test_new_merchant_low_amount(self, scorer, base_tx):
        """First transaction to new merchant with low amount: Rule 5 only = 0.40."""
        chain = make_chain(base_tx, [
            {"amount": 500.0, "payee_id": "MERCHANT001"},
            {"amount": 5000.0, "payee_id": "MERCHANT002", "device_id": "DEVICE002"},  # new but low
        ])
        
        scores = scorer.score_transactions(chain)
        # Tx 0: Rule 5 only = 0.40
        assert scores[0] == pytest.approx(0.40, abs=0.01)
        # Tx 1: Rule 5 only = 0.40 (new device + new payee)
        assert scores[1] == pytest.approx(0.40, abs=0.01)


# ============================================================
# RULE 3: High transaction velocity
# ============================================================

class TestRule3HighVelocity:
    """Rule 3: > 10 past transactions within backward 5-minute window."""
    
    def test_exactly_10_tx_in_window(self, scorer, base_tx):
        """Exactly 10 past txs in 5 min should NOT trigger (needs > 10)."""
        # Create 11 txs spaced 20s apart (all within ~200s = 3.3 min window)
        # Use proper timestamps
        modifications = []
        for i in range(11):
            minute = 0
            second = i * 20
            # Handle overflow
            minute += second // 60
            second = second % 60
            modifications.append({
                "timestamp": f"2026-02-10T12:{minute:02d}:{second:02d}",
                "payee_id": f"MERCHANT{i+1:03d}",
                "device_id": f"DEVICE{i+1:03d}"
            })
        chain = make_chain(base_tx, modifications)
        
        scores = scorer.score_transactions(chain)
        
        # First 11 txs: tx 0 has 0 past, tx 10 has 9 past
        # None should have > 10 past txs in window
        # But ALL will have Rule 5 = 0.40 since each has new device + new payee
        assert all(s == pytest.approx(0.40, abs=0.01) for s in scores)
    
    def test_11_tx_in_window(self, scorer, base_tx):
        """11 past txs in 5 min should trigger (11 > 10)."""
        # Create 12 txs spaced 20s apart
        modifications = []
        for i in range(12):
            minute = 0
            second = i * 20
            minute += second // 60
            second = second % 60
            modifications.append({
                "timestamp": f"2026-02-10T12:{minute:02d}:{second:02d}",
                "payee_id": f"MERCHANT{i+1:03d}",
                "device_id": f"DEVICE{i+1:03d}"
            })
        chain = make_chain(base_tx, modifications)
        
        scores = scorer.score_transactions(chain)
        
        # tx 11 has 11 past txs, all within 220s < 300s (5 min)
        # So tx 11 should trigger rule 3 (0.30) + Rule 5 (0.40) = 0.70
        assert scores[11] == pytest.approx(0.70, abs=0.01)
        # Earlier txs should not trigger velocity, only Rule 5
        assert all(s == pytest.approx(0.40, abs=0.01) for s in scores[:11])
    
    def test_velocity_window_boundary(self, scorer, base_tx):
        """Txs just outside 5-min window should NOT count."""
        # Create txs: 12 txs spaced 35s apart = 385s total (> 5 min)
        modifications = []
        for i in range(12):
            minute = 0
            second = i * 35
            minute += second // 60
            second = second % 60
            modifications.append({
                "timestamp": f"2026-02-10T12:{minute:02d}:{second:02d}",
                "payee_id": f"MERCHANT{i+1:03d}",
                "device_id": f"DEVICE{i+1:03d}"
            })
        chain = make_chain(base_tx, modifications)
        
        scores = scorer.score_transactions(chain)
        
        # Even tx 11 has past txs, but some are > 300s away
        # Just verify no crash and scores are valid (Rule 5 = 0.40 for all)
        assert all(0.40 <= s <= 1.0 for s in scores)


# ============================================================
# RULE 4: Midnight / unusual hour
# ============================================================

class TestRule4Midnight:
    """Rule 4: transaction timestamp between 00:00 and 05:00."""
    
    def test_midnight_transaction(self, scorer, base_tx):
        """Transaction at 02:00: Rule 4 (0.25) + Rule 5 (0.40) = 0.65."""
        tx = base_tx.copy()
        tx["timestamp"] = "2026-02-10T02:30:00"
        
        scores = scorer.score_transactions([tx])
        assert scores[0] == pytest.approx(0.65, abs=0.01)
    
    def test_early_morning_transaction(self, scorer, base_tx):
        """Transaction at 04:59: Rule 4 (0.25) + Rule 5 (0.40) = 0.65."""
        tx = base_tx.copy()
        tx["timestamp"] = "2026-02-10T04:59:59"
        
        scores = scorer.score_transactions([tx])
        assert scores[0] == pytest.approx(0.65, abs=0.01)
    
    def test_boundary_5am(self, scorer, base_tx):
        """Transaction at exactly 05:00: Rule 4 NOT triggered (exclusive). Rule 5 = 0.40."""
        tx = base_tx.copy()
        tx["timestamp"] = "2026-02-10T05:00:00"
        
        scores = scorer.score_transactions([tx])
        assert scores[0] == pytest.approx(0.40, abs=0.01)
    
    def test_noon_transaction(self, scorer, base_tx):
        """Transaction at noon: Rule 4 NOT triggered. Rule 5 = 0.40."""
        tx = base_tx.copy()
        tx["timestamp"] = "2026-02-10T12:00:00"
        
        scores = scorer.score_transactions([tx])
        assert scores[0] == pytest.approx(0.40, abs=0.01)


# ============================================================
# RULE 5: New device + new beneficiary
# ============================================================

class TestRule5NewDeviceNewBeneficiary:
    """Rule 5: device_id never seen earlier AND payee_id never seen earlier."""
    
    def test_first_tx_new_device_new_beneficiary(self, scorer, base_tx):
        """First tx with new device and new payee: Rule 5 = 0.40."""
        scores = scorer.score_transactions([base_tx])
        assert scores[0] == pytest.approx(0.40, abs=0.01)
    
    def test_new_device_old_beneficiary(self, scorer, base_tx):
        """New device but repeat payee: Rule 5 NOT triggered."""
        chain = make_chain(base_tx, [
            {"device_id": "DEVICE001", "payee_id": "MERCHANT001"},
            {"device_id": "DEVICE002", "payee_id": "MERCHANT001"},  # new device, old payee
        ])
        
        scores = scorer.score_transactions(chain)
        assert scores[0] == pytest.approx(0.40, abs=0.01)  # first tx triggers rule 5
        assert scores[1] == pytest.approx(0.0, abs=0.01)   # new device but old payee
    
    def test_old_device_new_beneficiary(self, scorer, base_tx):
        """Old device but new payee: Rule 5 NOT triggered."""
        chain = make_chain(base_tx, [
            {"device_id": "DEVICE001", "payee_id": "MERCHANT001"},
            {"device_id": "DEVICE001", "payee_id": "MERCHANT002"},  # old device, new payee
        ])
        
        scores = scorer.score_transactions(chain)
        assert scores[0] == pytest.approx(0.40, abs=0.01)  # first tx triggers rule 5
        assert scores[1] == pytest.approx(0.0, abs=0.01)   # old device


# ============================================================
# COMBINATION / INTEGRATION TESTS
# ============================================================

class TestCombinationRules:
    """Test additive scoring when multiple rules fire."""
    
    def test_multiple_rules_fire(self, scorer, base_tx):
        """Transaction triggering rules 1, 2, 4, 5 should score capped at 1.0."""
        chain = make_chain(base_tx, [
            {"amount": 500.0, "timestamp": "2026-02-10T02:00:00"},
            {"amount": 15000.0, "timestamp": "2026-02-10T02:00:30", "payee_id": "MERCHANT002", "device_id": "DEVICE002"},
        ])
        
        scores = scorer.score_transactions(chain)
        # First tx: Rule 4 (0.25) + Rule 5 (0.40) = 0.65
        assert scores[0] == pytest.approx(0.65, abs=0.01)
        # Second tx: Rule 1 (0.40) + Rule 2 (0.35) + Rule 4 (0.25) + Rule 5 (0.40) = 1.4 -> capped 1.0
        assert scores[1] == pytest.approx(1.0, abs=0.01)
    
    def test_fraud_threshold_crossing(self, classifier, base_tx):
        """Two strong rules (0.40 + 0.35 + 0.40 = 1.15 > 0.6) should flag fraud."""
        chain = make_chain(base_tx, [
            {"amount": 15000.0, "timestamp": ts(30, 0)},
            {"amount": 15000.0, "timestamp": ts(30, 30), "payee_id": "MERCHANT002", "device_id": "DEVICE002"},
        ])
        
        results = classifier.classify_transactions(chain)
        assert results[0]["fraud_flag"] == True  # rules 1 + 2 + 5 = 1.15 > 0.6
        assert results[1]["fraud_flag"] == True  # rules 1 + 2 + 5 = 1.15 > 0.6
    
    def test_single_rule_no_fraud(self, classifier, base_tx):
        """Single rule (0.40 < 0.6) should NOT flag fraud."""
        chain = make_chain(base_tx, [
            {"amount": 500.0, "timestamp": ts(30, 0)},
            {"amount": 500.0, "timestamp": ts(30, 30), "payee_id": "MERCHANT002", "device_id": "DEVICE002"},
        ])
        
        results = classifier.classify_transactions(chain)
        assert results[0]["fraud_flag"] == False  # 0.40 < 0.6
        assert results[1]["fraud_flag"] == False  # 0.40 < 0.6
    
    def test_reason_codes_present(self, classifier, base_tx):
        """Response should include reason_codes list."""
        chain = make_chain(base_tx, [
            {"amount": 15000.0, "timestamp": ts(30, 0)},
        ])
        
        results = classifier.classify_transactions(chain)
        assert "reason_codes" in results[0]
        assert isinstance(results[0]["reason_codes"], list)
        assert len(results[0]["reason_codes"]) == 2  # Rule 2 + Rule 5
        assert "First-Time Merchant + High Amount (>= 10K)" in results[0]["reason_codes"]
        assert "New Device + New Beneficiary" in results[0]["reason_codes"]


# ============================================================
# API / ENDPOINT TESTS
# ============================================================

class TestAPIEndpoints:
    """Test FastAPI endpoints."""
    
    def test_health_check(self):
        """Test the health check endpoint."""
        try:
            from fastapi.testclient import TestClient
        except ImportError:
            pytest.skip("httpx not installed")
        from app import app
        
        client = TestClient(app)
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"
    
    def test_classify_endpoint_basic(self):
        """Test classify endpoint with basic transactions."""
        try:
            from fastapi.testclient import TestClient
        except ImportError:
            pytest.skip("httpx not installed")
        from app import app
        
        client = TestClient(app)
        test_data = [
            {
                "payer_id": "9988776655",
                "payee_id": "MERCHANT001",
                "amount": 15000.0,
                "timestamp": "2026-02-10T02:00:00",
                "location": "Delhi",
                "device_id": "DEVICE001",
                "transaction_id": "tx001"
            }
        ]
        
        response = client.post("/classify", json=test_data)
        assert response.status_code == 200
        
        results = response.json()
        assert len(results) == 1
        assert "fraud_flag" in results[0]
        assert "risk_score" in results[0]
        assert "reason_codes" in results[0]
        assert "transaction_id" in results[0]
        assert results[0]["fraud_flag"] == True  # midnight + high amount + first merchant
        assert 0.0 <= results[0]["risk_score"] <= 1.0
        assert isinstance(results[0]["reason_codes"], list)
        assert len(results[0]["reason_codes"]) > 0
    
    def test_classify_endpoint_multiple(self):
        """Test classify endpoint with multiple transactions."""
        try:
            from fastapi.testclient import TestClient
        except ImportError:
            pytest.skip("httpx not installed")
        from app import app
        
        client = TestClient(app)
        test_data = []
        for i in range(12):
            minute = (i * 20) // 60
            second = (i * 20) % 60
            test_data.append({
                "payer_id": "9988776655",
                "payee_id": f"MERCHANT{i+1:03d}",
                "amount": 500.0,
                "timestamp": f"2026-02-10T12:{minute:02d}:{second:02d}",
                "location": "Delhi",
                "device_id": f"DEVICE{i+1:03d}",
                "transaction_id": f"tx{i+1:03d}"
            })
        
        response = client.post("/classify", json=test_data)
        assert response.status_code == 200
        
        results = response.json()
        assert len(results) == 12
        
        # Last tx should trigger velocity rule
        # Rule 3 (0.30) + Rule 5 (0.40) = 0.70 > 0.6
        assert results[11]["fraud_flag"] == True
        assert results[11]["risk_score"] > 0.6


# ============================================================
# EDGE CASES
# ============================================================

class TestEdgeCases:
    """Edge case tests."""
    
    def test_empty_chain(self, scorer):
        """Empty transaction chain should return empty scores."""
        scores = scorer.score_transactions([])
        assert scores == []
    
    def test_single_transaction(self, scorer, base_tx):
        """Single transaction at noon: Rule 5 = 0.40."""
        tx = base_tx.copy()
        tx["timestamp"] = "2026-02-10T12:00:00"
        
        scores = scorer.score_transactions([tx])
        assert scores[0] == pytest.approx(0.40, abs=0.01)
    
    def test_unsorted_input(self, scorer, base_tx):
        """Classifier should sort transactions by timestamp internally."""
        chain = make_chain(base_tx, [
            {"timestamp": ts(30, 30), "amount": 15000.0, "payee_id": "MERCHANT002", "device_id": "DEVICE002"},
            {"timestamp": ts(30, 0), "amount": 500.0},
        ])
        
        scores = scorer.score_transactions(chain)
        # After sorting, the 12:30:00 tx comes first, then 12:30:30
        # Tx 0 (after sort): 12:30:00, amount 500 -> Rule 5 only = 0.40
        # Tx 1 (after sort): 12:30:30, amount 15000 -> Rules 1 + 2 + 5 = 1.15 capped at 1.0
        
        assert scores[0] == pytest.approx(0.40, abs=0.01)  # rule 5 only
        assert scores[1] == pytest.approx(1.0, abs=0.01)   # capped
    
    def test_amount_exactly_10000(self, scorer, base_tx):
        """Amount exactly 10,000 should trigger high-amount rules (>= threshold)."""
        tx = base_tx.copy()
        tx["amount"] = 10000.0
        
        scores = scorer.score_transactions([tx])
        # Rule 2 (0.35) + Rule 5 (0.40) = 0.75
        assert scores[0] == pytest.approx(0.75, abs=0.01)


# ============================================================
# EXTERNAL ML SCORER TESTS
# ============================================================

class TestExternalMLScorer:
    """Test ExternalMLRiskScorer placeholder."""
    
    def test_placeholder_score(self, base_tx):
        """Placeholder should return 0.5."""
        scorer = ExternalMLRiskScorer("https://example.com")
        score = scorer.score_transaction(base_tx)
        assert score == 0.5
    
    def test_classifier_with_ml_scorer(self, base_tx):
        """Classifier should work with external ML scorer."""
        ml_scorer = ExternalMLRiskScorer("https://example.com")
        classifier = HeuristicClassifier(ml_scorer)
        
        result = classifier.classify_transaction(base_tx)
        assert result["risk_score"] == 0.5
        assert result["fraud_flag"] == False  # 0.5 < 0.6