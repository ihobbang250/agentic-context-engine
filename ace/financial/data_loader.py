"""
Utilities for loading financial data from JSON files.
"""

import json
from pathlib import Path
from typing import List, Dict, Optional

from .financial_sample import FinancialSample


def load_monthly_features_from_json(
    json_path: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    max_samples: Optional[int] = None,
) -> List[FinancialSample]:
    """
    Load financial samples from a JSON file containing monthly features.

    Expected JSON format:
    {
      "ticker": "AAPL",
      "data": [
        {
          "date": "2010-03-31",
          "returns_20d": [...],
          "realized_volatility_20d": 0.19,
          "monthly_return": 0.1137,
          ...
        },
        ...
      ]
    }

    Args:
        json_path: Path to JSON file
        start_date: Optional start date filter (e.g., "2010-01-01")
        end_date: Optional end date filter (e.g., "2020-12-31")
        max_samples: Maximum number of samples to load

    Returns:
        List of FinancialSample objects

    Raises:
        FileNotFoundError: If JSON file doesn't exist
        ValueError: If JSON format is invalid
    """
    json_path = Path(json_path)
    if not json_path.exists():
        raise FileNotFoundError(f"JSON file not found: {json_path}")

    # Load JSON data
    with open(json_path, 'r') as f:
        data = json.load(f)

    # Validate format
    if "ticker" not in data:
        raise ValueError("JSON must contain 'ticker' field")
    if "data" not in data:
        raise ValueError("JSON must contain 'data' field with list of monthly records")

    ticker = data["ticker"]
    monthly_data = data["data"]

    if not isinstance(monthly_data, list):
        raise ValueError("'data' field must be a list")

    # Convert to FinancialSample objects
    samples = []
    for record in monthly_data:
        if "date" not in record:
            raise ValueError("Each record must have 'date' field")
        if "monthly_return" not in record:
            raise ValueError("Each record must have 'monthly_return' field")

        # Apply date filters
        record_date = record["date"]
        if start_date and record_date < start_date:
            continue
        if end_date and record_date > end_date:
            continue

        # Create FinancialSample
        try:
            sample = FinancialSample.from_json_data(ticker, record)
            samples.append(sample)
        except Exception as e:
            print(f"Warning: Skipping record at {record_date} due to error: {e}")
            continue

        # Check max samples limit
        if max_samples and len(samples) >= max_samples:
            break

    if not samples:
        raise ValueError(
            f"No valid samples found in JSON file. "
            f"Applied filters: start_date={start_date}, end_date={end_date}, max_samples={max_samples}"
        )

    return samples


def get_feature_statistics(samples: List[FinancialSample]) -> Dict[str, dict]:
    """
    Compute statistics for each feature across all samples.

    Args:
        samples: List of FinancialSample objects

    Returns:
        Dictionary mapping feature name to statistics dict with keys:
        - count: number of non-None values
        - mean: average value
        - min: minimum value
        - max: maximum value
        - is_list: whether feature is a list type
    """
    if not samples:
        return {}

    # Collect all feature names
    all_features = set()
    for sample in samples:
        all_features.update(sample.get_feature_names())

    # Compute statistics
    stats = {}
    for feature_name in all_features:
        values = []
        is_list_feature = False

        for sample in samples:
            if feature_name in sample.features:
                value = sample.features[feature_name]
                if isinstance(value, list):
                    is_list_feature = True
                    # For list features, we can compute stats on the mean or last value
                    if value:
                        values.append(sum(value) / len(value))  # Use mean of list
                elif value is not None:
                    values.append(value)

        if values:
            stats[feature_name] = {
                "count": len(values),
                "mean": sum(values) / len(values),
                "min": min(values),
                "max": max(values),
                "is_list": is_list_feature,
            }

    return stats


def summarize_dataset(samples: List[FinancialSample]) -> str:
    """
    Create a human-readable summary of the dataset.

    Args:
        samples: List of FinancialSample objects

    Returns:
        Formatted string with dataset summary
    """
    if not samples:
        return "Empty dataset"

    lines = []
    lines.append(f"Dataset Summary")
    lines.append(f"=" * 60)
    lines.append(f"Stock: {samples[0].symbol}")
    lines.append(f"Total Samples: {len(samples)}")
    lines.append(f"Date Range: {samples[0].timestamp} to {samples[-1].timestamp}")
    lines.append(f"Features per Sample: {len(samples[0].features)}")
    lines.append("")

    # Return statistics
    returns = [s.target_return for s in samples]
    lines.append(f"Monthly Return Statistics:")
    lines.append(f"  Mean: {sum(returns) / len(returns):.4f} ({sum(returns) / len(returns) * 100:.2f}%)")
    lines.append(f"  Min: {min(returns):.4f} ({min(returns) * 100:.2f}%)")
    lines.append(f"  Max: {max(returns):.4f} ({max(returns) * 100:.2f}%)")
    lines.append(f"  Positive months: {sum(1 for r in returns if r > 0)} ({sum(1 for r in returns if r > 0) / len(returns) * 100:.1f}%)")
    lines.append("")

    # Feature categories
    feature_names = samples[0].get_feature_names()
    lines.append(f"Available Features ({len(feature_names)}):")

    # Group features by category
    categories = {
        "Returns/Volatility": [f for f in feature_names if any(k in f for k in ["return", "volatility", "vwap"])],
        "Volume": [f for f in feature_names if "volume" in f],
        "Technical": [f for f in feature_names if any(k in f for k in ["high", "low", "close", "ratio"])],
        "Fundamentals": [f for f in feature_names if any(k in f for k in ["price", "Ratio", "return", "margin", "turnover", "current"])],
        "Macro": [f for f in feature_names if any(k in f for k in ["fed", "cpi", "inflation", "unemployment", "sentiment", "industrial", "payroll", "claims", "retail"])],
    }

    for category, features in categories.items():
        if features:
            lines.append(f"  {category}: {len(features)} features")
            lines.append(f"    {', '.join(features[:3])}{'...' if len(features) > 3 else ''}")

    return "\n".join(lines)
