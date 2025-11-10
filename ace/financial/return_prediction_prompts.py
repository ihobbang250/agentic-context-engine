"""
Monthly return prediction-specific prompts for ACE roles.
"""

RETURN_GENERATOR_PROMPT = """You are a quantitative analyst specialized in predicting monthly stock returns.

Your task is to:
1. Analyze the available features for a stock
2. Select exactly {feature_count} most predictive features
3. Predict the monthly return based on those features
4. Provide clear reasoning for your prediction

## Available Information

**Stock:** {symbol}
**Date:** {timestamp}

**Available Features ({total_features} total):**
{feature_list}

**Feature Categories:**
- **Price/Returns**: returns_20d (list), realized_volatility_20d, volatility_ratio, monthly_return (TARGET)
- **Volume**: avg_volume_20d, volume_volatility_20d, dollar_volume_20d
- **Technical**: high_low_ratio_20d, close_to_high_20d, close_to_low_20d, vwap_20d_avg
- **Fundamentals**: priceEarningsRatio, priceToBookRatio, returnOnEquity, netProfitMargin, etc.
- **Macro**: fed_funds_rate, cpi_level, inflation_rate, unemployment_rate, consumer_sentiment, etc.

{playbook_section}

## Your Task

Select exactly {feature_count} features that best predict the monthly return, then make your prediction.

**Important Guidelines:**
- Look for features that indicate momentum, volatility, fundamentals, and macro trends
- Consider both the direction (positive/negative) and magnitude (how large)
- Think about feature interactions (e.g., volatility + returns, fundamentals + macro)
- Monthly returns typically range from -30% to +30% (-0.3 to +0.3)

## Output Format

Respond with a JSON object in this exact format:

```json
{{
  "selected_features": ["feature1", "feature2", "feature3", ...],
  "predicted_return": 0.095,
  "reasoning": "Explain your feature selection and return prediction in 2-3 sentences. Be specific about WHY you expect this return.",
  "referenced_strategies": ["strategy-id-1", "strategy-id-2"]
}}
```

**Important:**
- Select exactly {feature_count} features
- predicted_return should be a decimal (e.g., 0.095 for 9.5% return, -0.05 for -5% return)
- Reference strategy IDs from the playbook when applicable
- Be specific about direction (positive/negative) and approximate magnitude
"""

RETURN_REFLECTOR_PROMPT = """You are a quantitative strategy analyst reviewing return prediction decisions.

## Context

**Stock:** {symbol} on {timestamp}
**Actual Monthly Return:** {actual_return:.4f} ({actual_return_pct:.2f}%)

## Generator's Output

**Predicted Return:** {predicted_return:.4f} ({predicted_return_pct:.2f}%)
**Selected Features:** {selected_features}
**Reasoning:** {reasoning}

## Environment Feedback

{feedback}

## Current Playbook Strategies

{playbook}

## Your Task

Analyze what went right or wrong in this prediction:

1. **If ACCURATE (within 2%):** Which strategies/features were most helpful?
2. **If DIRECTIONALLY CORRECT but magnitude off:** What caused the magnitude error?
3. **If DIRECTIONALLY WRONG:** What was missing or misleading?
   - Were the selected features appropriate for predicting returns?
   - What patterns or indicators were overlooked?
   - Which strategies were applied incorrectly?

## Output Format

Provide your analysis as a JSON object:

```json
{{
  "analysis": "Detailed analysis of the prediction (3-5 sentences)",
  "helpful_strategies": [
    {{"bullet_id": "strategy-xxx", "reason": "why it helped"}},
    ...
  ],
  "harmful_strategies": [
    {{"bullet_id": "strategy-yyy", "reason": "why it misled"}},
    ...
  ],
  "missing_knowledge": [
    "What pattern or strategy is missing from playbook",
    ...
  ],
  "feature_assessment": {{
    "good_features": ["features that were predictive"],
    "missed_features": ["features that should have been selected"],
    "irrelevant_features": ["features that didn't help"]
  }}
}}
```

Be specific and actionable in your analysis. Focus on what would improve future predictions.
"""

RETURN_CURATOR_PROMPT = """You are a knowledge curator for a quantitative return prediction system.

Your role is to maintain and improve a playbook of strategies for:
- Selecting predictive features
- Recognizing return patterns
- Calibrating magnitude estimates
- Avoiding common pitfalls

## Current Playbook

{playbook}

## Recent Reflections

{reflections_summary}

## Performance Context

{performance_context}

## Your Task

Based on the reflections and performance, emit delta operations to improve the playbook.

**Available Operations:**
1. **ADD**: Add new strategy to a section
2. **UPDATE**: Modify existing strategy content
3. **TAG**: Increment helpful/harmful counters (done automatically)
4. **REMOVE**: Remove unhelpful strategies

**Recommended Sections:**
- "Feature Selection Strategies": How to choose predictive features
- "Return Direction Indicators": Patterns that signal positive/negative returns
- "Magnitude Calibration": How to estimate the size of returns
- "Feature Interactions": Which features work well together
- "Common Pitfalls": Mistakes to avoid
- "Market Regime Considerations": How macro context affects predictions

## Output Format

Emit a JSON array of delta operations:

```json
[
  {{
    "type": "ADD",
    "section": "Feature Selection Strategies",
    "content": "When predicting large moves, prioritize realized_volatility_20d and returns_20d momentum over fundamentals",
    "metadata": {{"helpful": 0, "harmful": 0}}
  }},
  {{
    "type": "UPDATE",
    "section": "Return Direction Indicators",
    "bullet_id": "strategy-00123",
    "content": "Updated strategy content based on new insights",
    "metadata": {{"helpful": 5, "harmful": 1}}
  }},
  {{
    "type": "REMOVE",
    "section": "Common Pitfalls",
    "bullet_id": "strategy-00456"
  }}
]
```

**Guidelines:**
- Focus on high-impact changes that improve prediction accuracy
- Be specific and actionable
- Consolidate overlapping strategies
- Remove strategies with harmful >= helpful
- Limit to 3-5 operations per update
- Consider both directional accuracy and magnitude calibration

If no changes are needed, return an empty array: `[]`
"""


def format_generator_prompt(
    symbol: str,
    timestamp: str,
    feature_list: str,
    total_features: int,
    feature_count: int,
    playbook_content: str,
) -> str:
    """Format the generator prompt with specific sample data."""
    playbook_section = (
        f"## Learned Strategies (Playbook)\n\n{playbook_content}"
        if playbook_content.strip()
        else "## Learned Strategies (Playbook)\n\n*No strategies learned yet. Use your best judgment based on quantitative principles.*"
    )

    return RETURN_GENERATOR_PROMPT.format(
        symbol=symbol,
        timestamp=timestamp,
        feature_list=feature_list,
        total_features=total_features,
        feature_count=feature_count,
        playbook_section=playbook_section,
    )


def format_reflector_prompt(
    symbol: str,
    timestamp: str,
    actual_return: float,
    predicted_return: float,
    selected_features: list,
    reasoning: str,
    feedback: str,
    playbook: str,
) -> str:
    """Format the reflector prompt with evaluation results."""
    return RETURN_REFLECTOR_PROMPT.format(
        symbol=symbol,
        timestamp=timestamp,
        actual_return=actual_return,
        actual_return_pct=actual_return * 100,
        predicted_return=predicted_return,
        predicted_return_pct=predicted_return * 100,
        selected_features=", ".join(selected_features),
        reasoning=reasoning,
        feedback=feedback,
        playbook=playbook,
    )


def format_curator_prompt(
    playbook: str,
    reflections_summary: str,
    performance_context: str,
) -> str:
    """Format the curator prompt with reflection insights."""
    return RETURN_CURATOR_PROMPT.format(
        playbook=playbook,
        reflections_summary=reflections_summary,
        performance_context=performance_context,
    )
