"""
Financial domain adaptation module for ACE.

This module implements ACE for financial tasks including:
- Monthly return prediction
- Regime classification
- Feature selection and strategy learning
"""

from .financial_sample import FinancialSample, format_features_as_text
from .financial_environment import RegimeClassificationEnvironment
from .return_prediction_environment import ReturnPredictionEnvironment
from .financial_prompts import (
    FINANCIAL_GENERATOR_PROMPT,
    FINANCIAL_REFLECTOR_PROMPT,
    FINANCIAL_CURATOR_PROMPT,
)
from .return_prediction_prompts import (
    RETURN_GENERATOR_PROMPT,
    RETURN_REFLECTOR_PROMPT,
    RETURN_CURATOR_PROMPT,
    format_generator_prompt,
    format_reflector_prompt,
    format_curator_prompt,
)
from .data_loader import (
    load_monthly_features_from_json,
    get_feature_statistics,
    summarize_dataset,
)

__all__ = [
    # Data structures
    "FinancialSample",
    "format_features_as_text",
    # Environments
    "RegimeClassificationEnvironment",
    "ReturnPredictionEnvironment",
    # Regime classification prompts
    "FINANCIAL_GENERATOR_PROMPT",
    "FINANCIAL_REFLECTOR_PROMPT",
    "FINANCIAL_CURATOR_PROMPT",
    # Return prediction prompts
    "RETURN_GENERATOR_PROMPT",
    "RETURN_REFLECTOR_PROMPT",
    "RETURN_CURATOR_PROMPT",
    "format_generator_prompt",
    "format_reflector_prompt",
    "format_curator_prompt",
    # Data loading
    "load_monthly_features_from_json",
    "get_feature_statistics",
    "summarize_dataset",
]
