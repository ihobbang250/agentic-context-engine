"""
Financial task environment for monthly return prediction.
"""

from typing import Dict, List, Optional
import json
import re

from ..adaptation import TaskEnvironment, EnvironmentResult, Sample
from .financial_sample import FinancialSample


class ReturnPredictionEnvironment(TaskEnvironment):
    """
    Environment for evaluating monthly return predictions.

    This environment:
    1. Parses the Generator's output for selected features and return prediction
    2. Compares prediction with actual monthly return
    3. Provides detailed feedback on prediction accuracy
    4. Tracks metrics like MAE, MSE, and directional accuracy
    """

    def __init__(
        self,
        require_feature_count: int = 10,
        tolerance_threshold: float = 0.02,  # 2% tolerance for "close" predictions
    ):
        """
        Args:
            require_feature_count: Expected number of features to select
            tolerance_threshold: Absolute error threshold to consider prediction "close enough"
        """
        self.require_feature_count = require_feature_count
        self.tolerance_threshold = tolerance_threshold

    def evaluate(self, sample: Sample, generator_output: str) -> EnvironmentResult:
        """
        Evaluate the Generator's return prediction and feature selection.

        Expected generator_output format (JSON):
        {
            "selected_features": ["feature1", "feature2", ...],
            "predicted_return": 0.095,
            "reasoning": "natural language explanation of why this return..."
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
        actual_return = financial_sample.target_return
        available_features = financial_sample.get_feature_names()

        # Parse generator output
        try:
            output_data = self._parse_generator_output(generator_output)
        except Exception as e:
            return EnvironmentResult(
                feedback=f"ERROR: Failed to parse output as JSON. Error: {str(e)}\n\nExpected format:\n{{\n  \"selected_features\": [...],\n  \"predicted_return\": 0.095,\n  \"reasoning\": \"...\"\n}}",
                ground_truth=str(actual_return),
                metrics={"parse_error": 1.0, "mae": 999.0},
            )

        selected_features = output_data.get("selected_features", [])
        predicted_return = output_data.get("predicted_return", 0.0)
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

        # Compute prediction errors
        absolute_error = abs(predicted_return - actual_return)
        squared_error = (predicted_return - actual_return) ** 2
        percentage_error = abs(absolute_error / actual_return) if actual_return != 0 else 999.0

        metrics["mae"] = absolute_error
        metrics["mse"] = squared_error
        metrics["mape"] = percentage_error

        # Check directional accuracy (same sign?)
        predicted_direction = "positive" if predicted_return > 0 else "negative" if predicted_return < 0 else "neutral"
        actual_direction = "positive" if actual_return > 0 else "negative" if actual_return < 0 else "neutral"
        directional_correct = predicted_direction == actual_direction
        metrics["directional_accuracy"] = 1.0 if directional_correct else 0.0

        # Build feedback
        if absolute_error <= self.tolerance_threshold:
            feedback_parts.append(
                f"✓ EXCELLENT: Predicted return {predicted_return:.4f} ({predicted_return*100:.2f}%) is very close to actual {actual_return:.4f} ({actual_return*100:.2f}%)"
            )
            feedback_parts.append(f"  Absolute error: {absolute_error:.4f} ({percentage_error*100:.1f}%)")
            metrics["prediction_quality"] = 1.0
        elif directional_correct:
            feedback_parts.append(
                f"◐ PARTIAL: Predicted return {predicted_return:.4f} ({predicted_return*100:.2f}%) has correct direction but magnitude is off"
            )
            feedback_parts.append(f"  Actual return: {actual_return:.4f} ({actual_return*100:.2f}%)")
            feedback_parts.append(f"  Absolute error: {absolute_error:.4f} ({percentage_error*100:.1f}%)")
            metrics["prediction_quality"] = 0.5
        else:
            feedback_parts.append(
                f"✗ INCORRECT: Predicted return {predicted_return:.4f} ({predicted_return*100:.2f}%) has wrong direction!"
            )
            feedback_parts.append(f"  Actual return: {actual_return:.4f} ({actual_return*100:.2f}%)")
            feedback_parts.append(f"  You predicted {predicted_direction} but actual was {actual_direction}")
            feedback_parts.append(f"  Absolute error: {absolute_error:.4f}")
            metrics["prediction_quality"] = 0.0

        # Show selected features and their values
        feedback_parts.append(f"\nSelected features: {', '.join(selected_features)}")
        feedback_parts.append(f"\nFeature values:")
        for feat in selected_features[:8]:  # Show first 8 features
            if feat in financial_sample.features:
                value = financial_sample.features[feat]
                if isinstance(value, list):
                    feedback_parts.append(f"  - {feat}: [list of {len(value)} values]")
                else:
                    feedback_parts.append(f"  - {feat}: {value:.6f}")

        if reasoning:
            feedback_parts.append(f"\nYour reasoning: {reasoning[:300]}...")

        # Provide hints for improvement
        if not directional_correct or absolute_error > self.tolerance_threshold:
            feedback_parts.append(
                f"\nHint: Consider whether these features truly indicate a "
                f"{actual_direction} return of {actual_return*100:.2f}%. "
                f"Look for features that correlate with the direction and magnitude of returns."
            )

        # Compute overall score
        metrics["score"] = (
            metrics["prediction_quality"] * 0.6
            + metrics["directional_accuracy"] * 0.2
            + metrics["correct_feature_count"] * 0.1
            + metrics["valid_features"] * 0.1
        )

        return EnvironmentResult(
            feedback="\n".join(feedback_parts),
            ground_truth=str(actual_return),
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
                if "predicted_return" in parsed or "selected_features" in parsed:
                    return parsed
            except json.JSONDecodeError:
                continue

        # If all fails, raise error
        raise ValueError("Could not find valid JSON in generator output")
