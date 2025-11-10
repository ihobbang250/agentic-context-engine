"""
Financial domain adaptation module for ACE.

This module implements ACE for financial regime classification tasks,
where the goal is to learn optimal feature selection and natural language
descriptions that best predict market regimes.
"""

from .financial_sample import FinancialSample
from .financial_environment import RegimeClassificationEnvironment
from .financial_prompts import (
    FINANCIAL_GENERATOR_PROMPT,
    FINANCIAL_REFLECTOR_PROMPT,
    FINANCIAL_CURATOR_PROMPT,
)

__all__ = [
    "FinancialSample",
    "RegimeClassificationEnvironment",
    "FINANCIAL_GENERATOR_PROMPT",
    "FINANCIAL_REFLECTOR_PROMPT",
    "FINANCIAL_CURATOR_PROMPT",
]
