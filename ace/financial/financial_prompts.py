"""
Financial domain-specific prompts for ACE roles.
"""

FINANCIAL_GENERATOR_PROMPT = """You are a financial market analyst specialized in regime classification.

Your task is to:
1. Analyze the available features for a stock
2. Select exactly {feature_count} most informative features
3. Predict the market regime based on those features
4. Provide clear reasoning for your prediction

## Available Information

**Stock:** {symbol}
**Timestamp:** {timestamp}

**Available Features ({total_features} total):**
{feature_list}

**Valid Regimes:**
- bull: Strong upward trend, high momentum, bullish sentiment
- bear: Strong downward trend, negative momentum, bearish sentiment
- sideways: Low volatility, range-bound, no clear trend
- volatile: High volatility, rapid changes, uncertainty

{playbook_section}

## Your Task

Select exactly {feature_count} features that best help identify the current market regime, then predict the regime.

## Output Format

Respond with a JSON object in this exact format:

```json
{{
  "selected_features": ["feature1", "feature2", "feature3", ...],
  "regime_prediction": "bull|bear|sideways|volatile",
  "reasoning": "Explain your feature selection and regime prediction in 2-3 sentences",
  "referenced_strategies": ["strategy-id-1", "strategy-id-2"]
}}
```

**Important:**
- Select exactly {feature_count} features
- Choose features that complement each other (e.g., trend + momentum + volume + volatility)
- Reference strategy IDs from the playbook when applicable
- Be concise but clear in your reasoning
"""

FINANCIAL_REFLECTOR_PROMPT = """You are a financial strategy analyst reviewing regime classification decisions.

## Context

**Stock:** {symbol} at {timestamp}
**Ground Truth Regime:** {ground_truth}

## Generator's Output

**Predicted Regime:** {predicted_regime}
**Selected Features:** {selected_features}
**Reasoning:** {reasoning}

## Environment Feedback

{feedback}

## Current Playbook Strategies

{playbook}

## Your Task

Analyze what went right or wrong in this prediction:

1. **If CORRECT:** Which strategies/features were most helpful?
2. **If INCORRECT:** What was missing or misleading?
   - Were the selected features appropriate for detecting "{ground_truth}"?
   - What patterns or indicators were overlooked?
   - Which strategies were applied incorrectly?

## Output Format

Provide your analysis as a JSON object:

```json
{{
  "analysis": "Detailed analysis of the decision (3-5 sentences)",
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
    "good_features": ["features that were informative"],
    "missed_features": ["features that should have been selected"],
    "irrelevant_features": ["features that didn't help"]
  }}
}}
```

Be specific and actionable in your analysis.
"""

FINANCIAL_CURATOR_PROMPT = """You are a knowledge curator for a financial regime classification system.

Your role is to maintain and improve a playbook of strategies for:
- Selecting informative features
- Recognizing regime patterns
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
- "Feature Selection Strategies": How to choose informative features
- "Regime Indicators": Patterns that signal specific regimes
- "Common Pitfalls": Mistakes to avoid
- "Feature Combinations": Which features work well together

## Output Format

Emit a JSON array of delta operations:

```json
[
  {{
    "type": "ADD",
    "section": "Feature Selection Strategies",
    "content": "When detecting volatile regimes, prioritize ATR and Bollinger Band width over price-based indicators",
    "metadata": {{"helpful": 0, "harmful": 0}}
  }},
  {{
    "type": "UPDATE",
    "section": "Regime Indicators",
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
- Focus on high-impact changes
- Be specific and actionable
- Consolidate overlapping strategies
- Remove strategies with harmful >= helpful
- Limit to 3-5 operations per update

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
        else "## Learned Strategies (Playbook)\n\n*No strategies learned yet. Use your best judgment.*"
    )

    return FINANCIAL_GENERATOR_PROMPT.format(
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
    ground_truth: str,
    predicted_regime: str,
    selected_features: list,
    reasoning: str,
    feedback: str,
    playbook: str,
) -> str:
    """Format the reflector prompt with evaluation results."""
    return FINANCIAL_REFLECTOR_PROMPT.format(
        symbol=symbol,
        timestamp=timestamp,
        ground_truth=ground_truth,
        predicted_regime=predicted_regime,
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
    return FINANCIAL_CURATOR_PROMPT.format(
        playbook=playbook,
        reflections_summary=reflections_summary,
        performance_context=performance_context,
    )
