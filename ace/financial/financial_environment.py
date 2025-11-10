"""
Financial task environment for regime classification.
"""

from typing import Dict, List, Optional
import json
import re

from ..adaptation import TaskEnvironment, EnvironmentResult, Sample
from .financial_sample import FinancialSample


class RegimeClassificationEnvironment(TaskEnvironment):
    """
    Environment for evaluating financial regime classification predictions.

    This environment:
    1. Parses the Generator's output for selected features and regime prediction
    2. Compares prediction with ground truth regime label
    3. Provides detailed feedback on what went right/wrong
    """

    def __init__(
        self,
        valid_regimes: Optional[List[str]] = None,
        require_feature_count: int = 10,
    ):
        """
        Args:
            valid_regimes: List of valid regime labels (e.g., ["bull", "bear", "sideways", "volatile"])
                          If None, any regime is accepted
            require_feature_count: Expected number of features to select
        """
        self.valid_regimes = valid_regimes
        self.require_feature_count = require_feature_count

    def evaluate(self, sample: Sample, generator_output: str) -> EnvironmentResult:
        """
        Evaluate the Generator's regime prediction and feature selection.

        Expected generator_output format (JSON):
        {
            "selected_features": ["feature1", "feature2", ...],
            "regime_prediction": "bull",
            "reasoning": "natural language explanation of why this regime..."
        }

        Args:
            sample: The financial sample (must have FinancialSample in metadata)
            generator_output: JSON string with prediction and selected features

        Returns:
            EnvironmentResult with feedback and metrics
        """
        # Extract FinancialSample from metadata
        if "financial_sample" not in sample.metadata:
            return EnvironmentResult(
                feedback="ERROR: No financial_sample found in sample metadata",
                ground_truth=None,
                metrics={"error": 1.0},
            )

        financial_sample: FinancialSample = sample.metadata["financial_sample"]
        ground_truth = financial_sample.regime_label
        available_features = financial_sample.get_feature_names()

        # Parse generator output
        try:
            output_data = self._parse_generator_output(generator_output)
        except Exception as e:
            return EnvironmentResult(
                feedback=f"ERROR: Failed to parse output as JSON. Error: {str(e)}\n\nExpected format:\n{{\n  \"selected_features\": [...],\n  \"regime_prediction\": \"...\",\n  \"reasoning\": \"...\"\n}}",
                ground_truth=ground_truth,
                metrics={"parse_error": 1.0, "correct": 0.0},
            )

        selected_features = output_data.get("selected_features", [])
        predicted_regime = output_data.get("regime_prediction", "").lower().strip()
        reasoning = output_data.get("reasoning", "")

        # Validate and compute metrics
        feedback_parts = []
        metrics = {}

        # Check feature count
        feature_count = len(selected_features)
        metrics["feature_count"] = feature_count
        if feature_count != self.require_feature_count:
            feedback_parts.append(
                f"⚠ Expected {self.require_feature_count} features, but got {feature_count}"
            )
            metrics["correct_feature_count"] = 0.0
        else:
            metrics["correct_feature_count"] = 1.0

        # Check if selected features exist
        invalid_features = [f for f in selected_features if f not in available_features]
        if invalid_features:
            feedback_parts.append(
                f"⚠ Invalid features selected: {invalid_features}\n"
                f"Available features: {available_features[:5]}... ({len(available_features)} total)"
            )
            metrics["valid_features"] = 0.0
        else:
            metrics["valid_features"] = 1.0

        # Check regime validity
        if self.valid_regimes and predicted_regime not in [r.lower() for r in self.valid_regimes]:
            feedback_parts.append(
                f"⚠ Invalid regime '{predicted_regime}'. Valid regimes: {self.valid_regimes}"
            )
            metrics["valid_regime"] = 0.0
        else:
            metrics["valid_regime"] = 1.0

        # Check correctness
        correct = predicted_regime == ground_truth.lower()
        metrics["correct"] = 1.0 if correct else 0.0

        if correct:
            feedback_parts.append(
                f"✓ CORRECT: Predicted regime '{predicted_regime}' matches ground truth!"
            )
            feedback_parts.append(f"\nSelected features: {', '.join(selected_features)}")
            if reasoning:
                feedback_parts.append(f"\nReasoning was: {reasoning[:200]}...")
        else:
            feedback_parts.append(
                f"✗ INCORRECT: Predicted '{predicted_regime}' but ground truth is '{ground_truth}'"
            )
            feedback_parts.append(f"\nSelected features: {', '.join(selected_features)}")
            feedback_parts.append(f"\nFeature values:")
            for feat in selected_features[:5]:  # Show first 5 features
                if feat in financial_sample.features:
                    feedback_parts.append(f"  - {feat}: {financial_sample.features[feat]:.4f}")
            feedback_parts.append(
                f"\nYour reasoning: {reasoning[:300]}..."
                if reasoning
                else "\nNo reasoning provided"
            )
            feedback_parts.append(
                f"\nHint: Consider whether these features really indicate a '{predicted_regime}' regime, "
                f"or if they actually suggest '{ground_truth}'"
            )

        # Compute overall score
        metrics["score"] = (
            metrics["correct"] * 0.7
            + metrics["correct_feature_count"] * 0.1
            + metrics["valid_features"] * 0.1
            + metrics["valid_regime"] * 0.1
        )

        return EnvironmentResult(
            feedback="\n".join(feedback_parts),
            ground_truth=ground_truth,
            metrics=metrics,
        )

    def _parse_generator_output(self, output: str) -> dict:
        """
        Parse the generator output to extract structured prediction.

        Tries to extract JSON from various formats:
        - Pure JSON
        - JSON wrapped in markdown code blocks
        - JSON embedded in text
        """
        # Try direct JSON parse
        try:
            return json.loads(output)
        except json.JSONDecodeError:
            pass

        # Try to extract JSON from markdown code block
        json_block_pattern = r"```(?:json)?\s*(\{.*?\})\s*```"
        match = re.search(json_block_pattern, output, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass

        # Try to find any JSON object in the text
        json_pattern = r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}"
        matches = re.findall(json_pattern, output, re.DOTALL)
        for match_str in matches:
            try:
                parsed = json.loads(match_str)
                # Check if it has expected keys
                if "regime_prediction" in parsed or "selected_features" in parsed:
                    return parsed
            except json.JSONDecodeError:
                continue

        # If all fails, raise error
        raise ValueError("Could not find valid JSON in generator output")
