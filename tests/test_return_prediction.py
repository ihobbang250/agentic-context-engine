"""
Unit tests for monthly return prediction ACE components.
"""

import unittest
import json
import tempfile
from pathlib import Path

from ace.financial import (
    FinancialSample,
    ReturnPredictionEnvironment,
    load_monthly_features_from_json,
    get_feature_statistics,
    summarize_dataset,
)
from ace.adaptation import Sample, EnvironmentResult


class TestReturnPredictionSample(unittest.TestCase):
    """Test FinancialSample for return prediction."""

    def test_create_sample_with_return(self):
        """Test creating a financial sample with target return."""
        sample = FinancialSample(
            symbol="AAPL",
            timestamp="2010-03-31",
            features={"realized_volatility_20d": 0.19, "priceEarningsRatio": 17.05},
            target_return=0.1137,
        )

        self.assertEqual(sample.symbol, "AAPL")
        self.assertEqual(sample.timestamp, "2010-03-31")
        self.assertEqual(sample.target_return, 0.1137)
        self.assertEqual(len(sample.features), 2)

    def test_from_json_data(self):
        """Test creating sample from JSON data format."""
        json_data = {
            "date": "2010-03-31",
            "realized_volatility_20d": 0.19,
            "monthly_return": 0.1137,
            "priceEarningsRatio": 17.05,
        }

        sample = FinancialSample.from_json_data("AAPL", json_data)

        self.assertEqual(sample.symbol, "AAPL")
        self.assertEqual(sample.timestamp, "2010-03-31")
        self.assertEqual(sample.target_return, 0.1137)
        self.assertIn("realized_volatility_20d", sample.features)
        self.assertIn("priceEarningsRatio", sample.features)
        self.assertNotIn("date", sample.features)
        self.assertNotIn("monthly_return", sample.features)


class TestReturnPredictionEnvironment(unittest.TestCase):
    """Test ReturnPredictionEnvironment."""

    def setUp(self):
        """Set up test environment."""
        self.env = ReturnPredictionEnvironment(
            require_feature_count=10,
            tolerance_threshold=0.02,
        )

        self.financial_sample = FinancialSample(
            symbol="AAPL",
            timestamp="2010-03-31",
            features={
                "realized_volatility_20d": 0.19,
                "priceEarningsRatio": 17.05,
                "returnOnEquity": 0.078,
                "fed_funds_rate": 0.16,
                "inflation_rate": 2.24,
            },
            target_return=0.1137,
        )

        self.sample = Sample(
            question="Predict return for AAPL",
            context="",
            ground_truth="0.1137",
            metadata={"financial_sample": self.financial_sample},
        )

    def test_accurate_prediction(self):
        """Test evaluation of accurate prediction (within tolerance)."""
        generator_output = json.dumps({
            "selected_features": [
                "realized_volatility_20d", "priceEarningsRatio", "returnOnEquity",
                "fed_funds_rate", "inflation_rate",
                "feature6", "feature7", "feature8", "feature9", "feature10"
            ],
            "predicted_return": 0.115,  # Very close to 0.1137
            "reasoning": "Moderate volatility with strong fundamentals",
        })

        result = self.env.evaluate(self.sample, generator_output)

        self.assertIsInstance(result, EnvironmentResult)
        self.assertEqual(result.ground_truth, "0.1137")
        self.assertLess(result.metrics["mae"], 0.002)
        self.assertEqual(result.metrics["prediction_quality"], 1.0)
        self.assertIn("EXCELLENT", result.feedback)

    def test_directionally_correct_prediction(self):
        """Test evaluation of prediction with correct direction but wrong magnitude."""
        generator_output = json.dumps({
            "selected_features": [
                "realized_volatility_20d", "priceEarningsRatio", "returnOnEquity",
                "fed_funds_rate", "inflation_rate",
                "feature6", "feature7", "feature8", "feature9", "feature10"
            ],
            "predicted_return": 0.05,  # Correct direction (positive) but magnitude off
            "reasoning": "Positive indicators",
        })

        result = self.env.evaluate(self.sample, generator_output)

        self.assertEqual(result.metrics["directional_accuracy"], 1.0)
        self.assertEqual(result.metrics["prediction_quality"], 0.5)
        self.assertIn("PARTIAL", result.feedback)

    def test_wrong_direction_prediction(self):
        """Test evaluation of prediction with wrong direction."""
        generator_output = json.dumps({
            "selected_features": [
                "realized_volatility_20d", "priceEarningsRatio", "returnOnEquity",
                "fed_funds_rate", "inflation_rate",
                "feature6", "feature7", "feature8", "feature9", "feature10"
            ],
            "predicted_return": -0.05,  # Wrong direction (negative when should be positive)
            "reasoning": "Bearish indicators",
        })

        result = self.env.evaluate(self.sample, generator_output)

        self.assertEqual(result.metrics["directional_accuracy"], 0.0)
        self.assertEqual(result.metrics["prediction_quality"], 0.0)
        self.assertIn("INCORRECT", result.feedback)
        self.assertIn("wrong direction", result.feedback)

    def test_metrics_computation(self):
        """Test computation of various metrics."""
        generator_output = json.dumps({
            "selected_features": [
                "realized_volatility_20d", "priceEarningsRatio", "returnOnEquity",
                "fed_funds_rate", "inflation_rate",
                "feature6", "feature7", "feature8", "feature9", "feature10"
            ],
            "predicted_return": 0.08,
            "reasoning": "Test",
        })

        result = self.env.evaluate(self.sample, generator_output)

        # Check all metrics are present
        self.assertIn("mae", result.metrics)
        self.assertIn("mse", result.metrics)
        self.assertIn("mape", result.metrics)
        self.assertIn("directional_accuracy", result.metrics)
        self.assertIn("prediction_quality", result.metrics)
        self.assertIn("score", result.metrics)

        # Check MAE computation
        expected_mae = abs(0.08 - 0.1137)
        self.assertAlmostEqual(result.metrics["mae"], expected_mae, places=6)


class TestDataLoader(unittest.TestCase):
    """Test data loading utilities."""

    def test_load_from_json(self):
        """Test loading samples from JSON file."""
        # Create temporary JSON file
        json_data = {
            "ticker": "AAPL",
            "data": [
                {
                    "date": "2010-03-31",
                    "realized_volatility_20d": 0.19,
                    "monthly_return": 0.1137,
                    "priceEarningsRatio": 17.05,
                },
                {
                    "date": "2010-04-30",
                    "realized_volatility_20d": 0.31,
                    "monthly_return": 0.095,
                    "priceEarningsRatio": 17.05,
                },
            ]
        }

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(json_data, f)
            temp_path = f.name

        try:
            samples = load_monthly_features_from_json(temp_path)

            self.assertEqual(len(samples), 2)
            self.assertEqual(samples[0].symbol, "AAPL")
            self.assertEqual(samples[0].timestamp, "2010-03-31")
            self.assertEqual(samples[0].target_return, 0.1137)
            self.assertIn("realized_volatility_20d", samples[0].features)
        finally:
            Path(temp_path).unlink()

    def test_load_with_filters(self):
        """Test loading with date filters and max_samples."""
        json_data = {
            "ticker": "AAPL",
            "data": [
                {"date": "2010-01-31", "monthly_return": 0.01, "feature1": 1.0},
                {"date": "2010-02-28", "monthly_return": 0.02, "feature1": 2.0},
                {"date": "2010-03-31", "monthly_return": 0.03, "feature1": 3.0},
                {"date": "2010-04-30", "monthly_return": 0.04, "feature1": 4.0},
            ]
        }

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(json_data, f)
            temp_path = f.name

        try:
            # Test date filter
            samples = load_monthly_features_from_json(
                temp_path,
                start_date="2010-02-01",
                end_date="2010-03-31"
            )
            self.assertEqual(len(samples), 2)
            self.assertEqual(samples[0].timestamp, "2010-02-28")

            # Test max_samples
            samples = load_monthly_features_from_json(temp_path, max_samples=2)
            self.assertEqual(len(samples), 2)
        finally:
            Path(temp_path).unlink()

    def test_get_feature_statistics(self):
        """Test feature statistics computation."""
        samples = [
            FinancialSample(
                symbol="AAPL",
                timestamp="2010-03-31",
                features={"vol": 0.19, "pe": 17.0},
                target_return=0.1137,
            ),
            FinancialSample(
                symbol="AAPL",
                timestamp="2010-04-30",
                features={"vol": 0.31, "pe": 17.5},
                target_return=0.095,
            ),
        ]

        stats = get_feature_statistics(samples)

        self.assertIn("vol", stats)
        self.assertIn("pe", stats)
        self.assertEqual(stats["vol"]["count"], 2)
        self.assertAlmostEqual(stats["vol"]["mean"], 0.25, places=2)
        self.assertEqual(stats["vol"]["min"], 0.19)
        self.assertEqual(stats["vol"]["max"], 0.31)

    def test_summarize_dataset(self):
        """Test dataset summary generation."""
        samples = [
            FinancialSample(
                symbol="AAPL",
                timestamp="2010-03-31",
                features={"vol": 0.19},
                target_return=0.1137,
            ),
            FinancialSample(
                symbol="AAPL",
                timestamp="2010-04-30",
                features={"vol": 0.31},
                target_return=-0.05,
            ),
        ]

        summary = summarize_dataset(samples)

        self.assertIn("AAPL", summary)
        self.assertIn("Total Samples: 2", summary)
        self.assertIn("2010-03-31", summary)
        self.assertIn("2010-04-30", summary)
        self.assertIn("Monthly Return Statistics", summary)


if __name__ == "__main__":
    unittest.main()
