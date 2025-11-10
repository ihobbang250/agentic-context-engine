"""
Unit tests for financial regime classification ACE components.
"""

import unittest
import json
from ace.financial import (
    FinancialSample,
    RegimeClassificationEnvironment,
)
from ace.financial.financial_prompts import (
    format_generator_prompt,
    format_reflector_prompt,
    format_curator_prompt,
)
from ace.adaptation import Sample, EnvironmentResult
from ace.playbook import Playbook, Bullet


class TestFinancialSample(unittest.TestCase):
    """Test FinancialSample data class."""

    def test_create_sample(self):
        """Test creating a financial sample."""
        sample = FinancialSample(
            symbol="AAPL",
            timestamp="2024-01-15",
            features={"rsi_14": 68.5, "macd": 1.8, "volume_ratio": 1.4},
            regime_label="bull",
            metadata={"sector": "Technology"},
        )

        self.assertEqual(sample.symbol, "AAPL")
        self.assertEqual(sample.timestamp, "2024-01-15")
        self.assertEqual(sample.regime_label, "bull")
        self.assertEqual(len(sample.features), 3)
        self.assertEqual(sample.metadata["sector"], "Technology")

    def test_get_feature_names(self):
        """Test getting feature names."""
        sample = FinancialSample(
            symbol="AAPL",
            timestamp="2024-01-15",
            features={"rsi_14": 68.5, "macd": 1.8, "volume_ratio": 1.4},
            regime_label="bull",
        )

        feature_names = sample.get_feature_names()
        self.assertEqual(len(feature_names), 3)
        self.assertIn("rsi_14", feature_names)
        self.assertIn("macd", feature_names)
        self.assertIn("volume_ratio", feature_names)

    def test_get_features_subset(self):
        """Test extracting feature subset."""
        sample = FinancialSample(
            symbol="AAPL",
            timestamp="2024-01-15",
            features={"rsi_14": 68.5, "macd": 1.8, "volume_ratio": 1.4},
            regime_label="bull",
        )

        subset = sample.get_features_subset(["rsi_14", "macd"])
        self.assertEqual(len(subset), 2)
        self.assertEqual(subset["rsi_14"], 68.5)
        self.assertEqual(subset["macd"], 1.8)

    def test_to_dict_from_dict(self):
        """Test serialization."""
        sample = FinancialSample(
            symbol="AAPL",
            timestamp="2024-01-15",
            features={"rsi_14": 68.5, "macd": 1.8},
            regime_label="bull",
            metadata={"sector": "Technology"},
        )

        # Convert to dict
        sample_dict = sample.to_dict()
        self.assertIsInstance(sample_dict, dict)
        self.assertEqual(sample_dict["symbol"], "AAPL")

        # Convert back
        restored = FinancialSample.from_dict(sample_dict)
        self.assertEqual(restored.symbol, sample.symbol)
        self.assertEqual(restored.regime_label, sample.regime_label)
        self.assertEqual(restored.features, sample.features)


class TestRegimeClassificationEnvironment(unittest.TestCase):
    """Test RegimeClassificationEnvironment."""

    def setUp(self):
        """Set up test environment."""
        self.env = RegimeClassificationEnvironment(
            valid_regimes=["bull", "bear", "sideways", "volatile"],
            require_feature_count=10,
        )

        self.financial_sample = FinancialSample(
            symbol="AAPL",
            timestamp="2024-01-15",
            features={
                "rsi_14": 68.5,
                "macd": 1.8,
                "volume_ratio": 1.4,
                "atr_14": 2.1,
                "price_change_20d": 15.2,
            },
            regime_label="bull",
        )

        self.sample = Sample(
            question="Predict regime for AAPL",
            context="",
            ground_truth="bull",
            metadata={"financial_sample": self.financial_sample},
        )

    def test_correct_prediction(self):
        """Test evaluation of correct prediction."""
        generator_output = json.dumps({
            "selected_features": [
                "rsi_14", "macd", "volume_ratio", "atr_14", "price_change_20d",
                "feature6", "feature7", "feature8", "feature9", "feature10"
            ],
            "regime_prediction": "bull",
            "reasoning": "Strong upward momentum",
        })

        result = self.env.evaluate(self.sample, generator_output)

        self.assertIsInstance(result, EnvironmentResult)
        self.assertEqual(result.ground_truth, "bull")
        self.assertEqual(result.metrics["correct"], 1.0)
        self.assertIn("CORRECT", result.feedback)

    def test_incorrect_prediction(self):
        """Test evaluation of incorrect prediction."""
        generator_output = json.dumps({
            "selected_features": [
                "rsi_14", "macd", "volume_ratio", "atr_14", "price_change_20d",
                "feature6", "feature7", "feature8", "feature9", "feature10"
            ],
            "regime_prediction": "bear",
            "reasoning": "Negative indicators",
        })

        result = self.env.evaluate(self.sample, generator_output)

        self.assertEqual(result.metrics["correct"], 0.0)
        self.assertIn("INCORRECT", result.feedback)
        self.assertIn("bull", result.feedback.lower())

    def test_wrong_feature_count(self):
        """Test validation of feature count."""
        generator_output = json.dumps({
            "selected_features": ["rsi_14", "macd"],  # Only 2, need 10
            "regime_prediction": "bull",
            "reasoning": "Test",
        })

        result = self.env.evaluate(self.sample, generator_output)

        self.assertEqual(result.metrics["correct_feature_count"], 0.0)
        self.assertIn("Expected 10 features", result.feedback)

    def test_invalid_regime(self):
        """Test validation of regime."""
        generator_output = json.dumps({
            "selected_features": [
                "rsi_14", "macd", "volume_ratio", "atr_14", "price_change_20d",
                "feature6", "feature7", "feature8", "feature9", "feature10"
            ],
            "regime_prediction": "invalid_regime",
            "reasoning": "Test",
        })

        result = self.env.evaluate(self.sample, generator_output)

        self.assertEqual(result.metrics["valid_regime"], 0.0)
        self.assertIn("Invalid regime", result.feedback)

    def test_parse_json_from_markdown(self):
        """Test parsing JSON from markdown code block."""
        generator_output = """
        Here's my prediction:
        ```json
        {
            "selected_features": ["rsi_14", "macd", "volume_ratio", "atr_14", "price_change_20d",
                                  "f6", "f7", "f8", "f9", "f10"],
            "regime_prediction": "bull",
            "reasoning": "Test"
        }
        ```
        """

        result = self.env.evaluate(self.sample, generator_output)

        self.assertIsInstance(result, EnvironmentResult)
        self.assertEqual(result.metrics["correct"], 1.0)

    def test_missing_financial_sample(self):
        """Test error handling when financial_sample is missing."""
        bad_sample = Sample(
            question="Test",
            context="",
            ground_truth="bull",
            metadata={},  # No financial_sample
        )

        result = self.env.evaluate(bad_sample, "{}")

        self.assertIn("ERROR", result.feedback)
        self.assertIn("No financial_sample", result.feedback)

    def test_invalid_json(self):
        """Test error handling for invalid JSON."""
        result = self.env.evaluate(self.sample, "not valid json")

        self.assertIn("ERROR", result.feedback)
        self.assertEqual(result.metrics.get("parse_error", 0), 1.0)


class TestFinancialPrompts(unittest.TestCase):
    """Test financial prompt formatting."""

    def test_format_generator_prompt(self):
        """Test generator prompt formatting."""
        prompt = format_generator_prompt(
            symbol="AAPL",
            timestamp="2024-01-15",
            feature_list="  - rsi_14: 68.5\n  - macd: 1.8",
            total_features=20,
            feature_count=10,
            playbook_content="Test playbook",
        )

        self.assertIn("AAPL", prompt)
        self.assertIn("2024-01-15", prompt)
        self.assertIn("rsi_14", prompt)
        self.assertIn("Test playbook", prompt)
        self.assertIn("10", prompt)

    def test_format_reflector_prompt(self):
        """Test reflector prompt formatting."""
        prompt = format_reflector_prompt(
            symbol="AAPL",
            timestamp="2024-01-15",
            ground_truth="bull",
            predicted_regime="bear",
            selected_features=["rsi_14", "macd"],
            reasoning="Test reasoning",
            feedback="Wrong prediction",
            playbook="Test playbook",
        )

        self.assertIn("AAPL", prompt)
        self.assertIn("bull", prompt)
        self.assertIn("bear", prompt)
        self.assertIn("rsi_14", prompt)
        self.assertIn("Wrong prediction", prompt)

    def test_format_curator_prompt(self):
        """Test curator prompt formatting."""
        prompt = format_curator_prompt(
            playbook="Test playbook",
            reflections_summary="Reflection 1\n\nReflection 2",
            performance_context="50% accuracy",
        )

        self.assertIn("Test playbook", prompt)
        self.assertIn("Reflection 1", prompt)
        self.assertIn("50% accuracy", prompt)


if __name__ == "__main__":
    unittest.main()
