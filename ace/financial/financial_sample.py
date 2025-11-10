"""
Financial sample data structures for regime classification.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import json


@dataclass
class FinancialSample:
    """
    Represents a financial time series sample with features and regime label.

    Attributes:
        symbol: Stock ticker symbol (e.g., "AAPL", "MSFT")
        timestamp: Time period identifier (e.g., "2024-01-15")
        features: Dictionary of feature name -> value
                 Keys are feature names (e.g., "rsi_14", "macd", "volume_ratio")
                 Values are the computed feature values
        regime_label: Ground truth market regime (e.g., "bull", "bear", "sideways", "volatile")
        metadata: Optional additional information (e.g., sector, market cap)
    """

    symbol: str
    timestamp: str
    features: Dict[str, float]
    regime_label: str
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
            "regime_label": self.regime_label,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "FinancialSample":
        """Create FinancialSample from dictionary."""
        return cls(
            symbol=data["symbol"],
            timestamp=data["timestamp"],
            features=data["features"],
            regime_label=data["regime_label"],
            metadata=data.get("metadata", {}),
        )

    def __repr__(self) -> str:
        feature_count = len(self.features)
        return f"FinancialSample(symbol={self.symbol}, timestamp={self.timestamp}, features={feature_count}, regime={self.regime_label})"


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
