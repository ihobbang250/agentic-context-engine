"""
Financial sample data structures for monthly return prediction.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union
import json


@dataclass
class FinancialSample:
    """
    Represents a financial time series sample with features and target return.

    Attributes:
        symbol: Stock ticker symbol (e.g., "AAPL", "MSFT")
        timestamp: Time period identifier (e.g., "2010-03-31")
        features: Dictionary of feature name -> value
                 Keys are feature names (e.g., "realized_volatility_20d", "priceEarningsRatio")
                 Values are the computed feature values
        target_return: Ground truth monthly return (e.g., 0.11374407582938384 for 11.37% return)
        metadata: Optional additional information (e.g., sector, market cap)
    """

    symbol: str
    timestamp: str
    features: Dict[str, Union[float, List[float]]]
    target_return: float
    metadata: Optional[Dict[str, any]] = field(default_factory=dict)

    def get_feature_names(self) -> List[str]:
        """Returns list of all available feature names."""
        return list(self.features.keys())

    def get_features_subset(self, feature_names: List[str]) -> Dict[str, float]:
        """
        Returns a subset of features.

        Args:
            feature_names: List of feature names to extract

        Returns:
            Dictionary with only the requested features
        """
        return {name: self.features[name] for name in feature_names if name in self.features}

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "symbol": self.symbol,
            "timestamp": self.timestamp,
            "features": self.features,
            "target_return": self.target_return,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "FinancialSample":
        """Create FinancialSample from dictionary."""
        return cls(
            symbol=data["symbol"],
            timestamp=data["timestamp"],
            features=data["features"],
            target_return=data["target_return"],
            metadata=data.get("metadata", {}),
        )

    @classmethod
    def from_json_data(cls, ticker: str, monthly_data: dict) -> "FinancialSample":
        """
        Create FinancialSample from JSON data format.

        Args:
            ticker: Stock ticker symbol
            monthly_data: Dictionary with 'date' and feature fields

        Returns:
            FinancialSample instance
        """
        # Extract date and monthly_return
        date = monthly_data.get("date")
        target_return = monthly_data.get("monthly_return")

        # All other fields are features
        features = {k: v for k, v in monthly_data.items() if k not in ["date", "monthly_return"]}

        return cls(
            symbol=ticker,
            timestamp=date,
            features=features,
            target_return=target_return,
            metadata={}
        )

    def __repr__(self) -> str:
        feature_count = len(self.features)
        return f"FinancialSample(symbol={self.symbol}, timestamp={self.timestamp}, features={feature_count}, target_return={self.target_return:.4f})"


def format_features_as_text(features: Dict[str, float], max_decimals: int = 4) -> str:
    """
    Format features dictionary as human-readable text.

    Args:
        features: Dictionary of feature name -> value
        max_decimals: Maximum decimal places to show

    Returns:
        Formatted string with features
    """
    lines = []
    for name, value in sorted(features.items()):
        formatted_value = f"{value:.{max_decimals}f}".rstrip('0').rstrip('.')
        lines.append(f"  - {name}: {formatted_value}")
    return "\n".join(lines)
