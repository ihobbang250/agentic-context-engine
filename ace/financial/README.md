# Financial Regime Classification with ACE

This module extends ACE (Agentic Context Engineering) for financial regime classification tasks. It demonstrates how to use ACE for:

1. **Feature Selection**: Learning which features (RSI, MACD, volume, etc.) are most informative
2. **Regime Recognition**: Identifying market regimes (bull, bear, sideways, volatile)
3. **Strategy Evolution**: Building a playbook of successful patterns over time

## Overview

Unlike the base ACE implementation for Q&A tasks, this financial module:

- Works with **time series features** instead of text
- Learns to **select optimal feature subsets** (e.g., 10 out of 20 features)
- Predicts **discrete regime labels** instead of generating free-form answers
- Builds strategies for **pattern recognition in financial data**

## Architecture

```
FinancialSample → Generator (selects features + predicts regime)
                      ↓
                 Environment (evaluates prediction)
                      ↓
                 Reflector (analyzes what went wrong/right)
                      ↓
                 Curator (updates playbook strategies)
                      ↓
                 Playbook (evolves over iterations)
```

### Key Components

1. **FinancialSample** (`financial_sample.py`)
   - Data structure for stock time series with features
   - Contains: symbol, timestamp, features dict, regime label
   - Helper methods for feature extraction

2. **RegimeClassificationEnvironment** (`financial_environment.py`)
   - Evaluates Generator's predictions
   - Validates feature selection and regime prediction
   - Provides detailed feedback for learning

3. **Financial Prompts** (`financial_prompts.py`)
   - Specialized prompts for financial domain
   - Generator: Feature selection + regime prediction
   - Reflector: Analysis of prediction accuracy
   - Curator: Strategy refinement decisions

## Usage Example

### 1. Create Financial Samples

```python
from ace.financial import FinancialSample

sample = FinancialSample(
    symbol="AAPL",
    timestamp="2024-01-15",
    features={
        "rsi_14": 68.5,
        "macd": 1.8,
        "volume_ratio": 1.4,
        "atr_14": 2.1,
        "price_change_20d": 15.2,
        # ... more features
    },
    regime_label="bull",  # Ground truth
    metadata={"sector": "Technology"}
)
```

### 2. Set Up ACE Components

```python
from ace.financial import RegimeClassificationEnvironment
from ace.adaptation import OfflineAdapter, Sample
from ace.playbook import Playbook
from ace.llm import LLMClient  # Use your preferred LLM
from ace.roles import Generator, Reflector, Curator

# Create environment
environment = RegimeClassificationEnvironment(
    valid_regimes=["bull", "bear", "sideways", "volatile"],
    require_feature_count=10
)

# Initialize roles with your LLM client
llm = YourLLMClient()  # e.g., OpenAI, Anthropic, etc.
generator = Generator(llm)
reflector = Reflector(llm)
curator = Curator(llm)

# Create adapter
adapter = OfflineAdapter(
    generator=generator,
    reflector=reflector,
    curator=curator,
    environment=environment,
    playbook=Playbook()
)
```

### 3. Convert to ACE Samples

```python
# Wrap FinancialSample in ACE Sample format
ace_sample = Sample(
    question=f"Predict regime for {sample.symbol} on {sample.timestamp}",
    context="",
    ground_truth=sample.regime_label,
    metadata={"financial_sample": sample}
)
```

### 4. Run Adaptation

```python
# Train the playbook
adapter.adapt(
    samples=[ace_sample1, ace_sample2, ...],
    epochs=3,
    curate_every=5  # Update playbook every 5 samples
)

# Playbook now contains learned strategies
print(adapter.playbook.as_prompt())
```

### 5. Expected Output Format

The Generator should produce JSON output:

```json
{
  "selected_features": [
    "price_change_20d",
    "rsi_14",
    "macd",
    "volume_ratio",
    "atr_14",
    "moving_avg_20",
    "adx",
    "stoch_k",
    "momentum_10",
    "cci"
  ],
  "regime_prediction": "bull",
  "reasoning": "Strong upward momentum indicated by high RSI (68.5) and positive MACD (1.8). Price has increased 15.2% over 20 days with elevated volume.",
  "referenced_strategies": ["strategy-00042", "strategy-00127"]
}
```

## Example Playbook Evolution

After several iterations, the playbook might contain:

```markdown
## Feature Selection Strategies
- [strategy-00001] For volatile regimes, prioritize ATR and Bollinger Band width (helpful=8, harmful=0)
- [strategy-00002] Volume ratio and RSI together strongly indicate bull/bear transitions (helpful=12, harmful=1)

## Regime Indicators
- [strategy-00042] RSI > 65 + positive MACD + volume_ratio > 1.2 → likely bull (helpful=15, harmful=2)
- [strategy-00127] ATR > 10 + price_change variance high → volatile regime (helpful=9, harmful=1)

## Common Pitfalls
- [strategy-00089] Don't rely solely on price_change_1d - too noisy (helpful=3, harmful=7)
- [strategy-00156] Moving averages alone insufficient for volatile detection (helpful=2, harmful=5)
```

## Running the Demo

```bash
# Install dependencies
pip install -r requirements.txt

# Run example (requires litellm and rich)
python examples/financial_regime_ace.py

# Run tests
python -m unittest tests.test_financial -v
```

**Note**: The demo uses `DummyLLMClient` for illustration. For real usage, replace with:
- OpenAI API: `ace.llm_providers.OpenAILLMClient`
- Anthropic API: `ace.llm_providers.AnthropicLLMClient`
- Local models: `ace.llm.TransformersLLMClient`

## Customization

### Add Custom Features

```python
sample = FinancialSample(
    symbol="AAPL",
    features={
        "your_custom_feature": 123.45,
        "another_feature": 67.89,
        # ...
    },
    regime_label="bull"
)
```

### Define Custom Regimes

```python
environment = RegimeClassificationEnvironment(
    valid_regimes=["accumulation", "markup", "distribution", "markdown"],
    require_feature_count=15
)
```

### Modify Prompts

Edit `financial_prompts.py` to customize:
- Feature selection instructions
- Regime definitions
- Reflection questions
- Curation guidelines

## Integration with Real Data

To use with real financial data:

1. **Load market data** (e.g., from yfinance, pandas_datareader)
2. **Compute features** (technical indicators using talib, pandas_ta)
3. **Label regimes** (manually, or using algorithms like HMM, clustering)
4. **Create FinancialSamples** from your data
5. **Run ACE adaptation** to build a playbook
6. **Save playbook** for production use: `playbook.save_json("playbook.json")`

## Performance Metrics

The environment tracks:
- `correct`: Whether regime prediction matches ground truth (0 or 1)
- `correct_feature_count`: Whether exactly N features selected (0 or 1)
- `valid_features`: Whether all selected features exist (0 or 1)
- `valid_regime`: Whether predicted regime is in valid set (0 or 1)
- `score`: Weighted combination (70% correct + 30% validity)

## Limitations

- Assumes discrete regime labels (not continuous values)
- Requires feature names to be consistent across samples
- Generator must produce valid JSON (with fallback parsing)
- Playbook strategies are text-based (not learned weights)

## Future Extensions

- Multi-asset regime classification
- Temporal feature selection (different features at different times)
- Confidence scores for predictions
- Integration with backtesting frameworks
- Real-time regime monitoring

## References

- Base ACE implementation: `ace/adaptation.py`
- Example for Q&A tasks: `examples/kayba_ace_test.py`
- ACE paper: "Agentic Context Engineering" (arXiv:2510.04618)
