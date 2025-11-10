"""
Monthly Return Prediction with ACE (Simplified Version)

This example demonstrates how to use ACE for monthly return prediction
using the standard Generator/Reflector/Curator with custom prompts.
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
from collections import deque

from ace.financial import (
    load_monthly_features_from_json,
    summarize_dataset,
    ReturnPredictionEnvironment,
)
from ace.adaptation import OfflineAdapter, Sample
from ace.playbook import Playbook
from ace.llm import DummyLLMClient
from ace.roles import Generator, Reflector, Curator


def format_sample_context(financial_sample):
    """Format financial sample as context string."""
    lines = [
        f"Stock: {financial_sample.symbol}",
        f"Date: {financial_sample.timestamp}",
        f"",
        f"Available Features ({len(financial_sample.features)} total):",
    ]

    for name, value in sorted(financial_sample.features.items()):
        if isinstance(value, list):
            lines.append(f"  - {name}: [list of {len(value)} daily returns]")
        else:
            lines.append(f"  - {name}: {value:.6f}")

    lines.append("")
    lines.append("Task: Select exactly 10 most predictive features and predict the monthly return.")
    lines.append("Output as JSON: {\"selected_features\": [...], \"predicted_return\": 0.095, \"reasoning\": \"...\"}")

    return "\n".join(lines)


def main():
    """Run the monthly return prediction ACE demo."""
    print("="*80)
    print("Monthly Return Prediction with ACE (Simplified)")
    print("="*80)
    print()

    # Load data from JSON file
    json_path = Path(__file__).parent.parent / "aapl_monthly_features.json"

    if not json_path.exists():
        print(f"ERROR: Data file not found: {json_path}")
        print()
        print("Please ensure 'aapl_monthly_features.json' exists in the repository root.")
        return

    print(f"Loading data from: {json_path}")
    try:
        financial_samples = load_monthly_features_from_json(
            str(json_path),
            max_samples=3  # Use all 3 samples in the demo file
        )
    except Exception as e:
        print(f"ERROR loading data: {e}")
        return

    # Display dataset summary
    print()
    print(summarize_dataset(financial_samples))
    print()

    # Convert to ACE samples with formatted context
    # Create separate mapping for financial_samples to avoid JSON serialization issues
    sample_to_financial = {}
    samples = []
    for idx, fs in enumerate(financial_samples):
        sample = Sample(
            question=f"Predict the monthly return for {fs.symbol} on {fs.timestamp}. Target: {fs.target_return:.4f}",
            context=format_sample_context(fs),
            ground_truth=str(fs.target_return),
            metadata={
                "sample_index": idx,
                "symbol": fs.symbol,
                "timestamp": fs.timestamp,
                "target_return": fs.target_return,
            }
        )
        # Map sample to financial_sample (for environment to use)
        sample_to_financial[id(sample)] = fs
        samples.append(sample)

    print(f"Created {len(samples)} ACE samples")
    print()

    # Setup ACE components with standard roles
    print("Setting up ACE components...")

    # Note: Using DummyLLMClient for demo
    # Queue enough responses for all operations (generator, reflector, curator per sample per epoch)
    dummy_response = json.dumps({
        "selected_features": [
            "realized_volatility_20d", "volatility_ratio", "avg_volume_20d",
            "priceEarningsRatio", "returnOnEquity", "fed_funds_rate",
            "inflation_rate", "unemployment_rate", "consumer_sentiment",
            "industrial_production"
        ],
        "predicted_return": 0.05,
        "reasoning": "Moderate volatility with positive fundamentals",
        "bullet_ids": [],
        "final_answer": "0.05"
    })

    # Need responses for: (generator + reflector + curator) * samples * epochs
    # 3 samples * 2 epochs * 3 roles = 18 responses
    responses_queue = deque([dummy_response] * 20)  # Extra for safety
    llm_client = DummyLLMClient(responses=responses_queue)

    # Use standard ACE roles
    generator = Generator(llm_client)
    reflector = Reflector(llm_client)
    curator = Curator(llm_client)

    # Create environment with wrapper to inject financial_sample
    base_environment = ReturnPredictionEnvironment(
        require_feature_count=10,
        tolerance_threshold=0.02
    )

    # Wrapper to inject financial_sample into metadata before evaluation
    class EnvironmentWrapper:
        def __init__(self, base_env, sample_mapping):
            self.base_env = base_env
            self.sample_mapping = sample_mapping

        def evaluate(self, sample, generator_output):
            # Temporarily inject financial_sample into metadata
            sample.metadata["financial_sample"] = self.sample_mapping[id(sample)]
            result = self.base_env.evaluate(sample, generator_output)
            # Remove it after evaluation to avoid JSON serialization issues
            del sample.metadata["financial_sample"]
            return result

    environment = EnvironmentWrapper(base_environment, sample_to_financial)

    # Create adapter
    adapter = OfflineAdapter(
        generator=generator,
        reflector=reflector,
        curator=curator,
        playbook=Playbook(),
        enable_explainability=False  # Disable for simpler demo
    )

    print("✓ Components initialized")
    print(f"  Using {type(llm_client).__name__} (replace with real LLM for production)")
    print()

    # Run adaptation
    print("Running ACE adaptation...")
    print("="*80)
    print()

    try:
        results = adapter.run(
            samples=samples,
            environment=environment,
            epochs=2,
        )

        print()
        print("="*80)
        print(f"✓ Processed {len(results)} samples across 2 epochs")
        print("="*80)

    except Exception as e:
        print(f"ERROR during adaptation: {e}")
        import traceback
        traceback.print_exc()
        return

    # Show final playbook
    print()
    if adapter.playbook.bullets():
        print("Final Playbook:")
        print()
        print(adapter.playbook.as_prompt())
        print()
        print(f"Total strategies: {len(adapter.playbook.bullets())}")
    else:
        print("Note: Playbook is empty (DummyLLMClient doesn't produce real updates)")
        print("Replace with a real LLM client to see actual learning")

    print()
    print("="*80)
    print("✓ Demo complete!")
    print("="*80)
    print()
    print("Next steps:")
    print("1. Replace DummyLLMClient with real LLM:")
    print("   from ace.llm_providers import LiteLLMClient")
    print("   llm = LiteLLMClient(model='gpt-4')")
    print("2. Use full dataset (remove max_samples limit)")
    print("3. Increase epochs for better learning")
    print("4. Save playbook: adapter.playbook.save_json('playbook.json')")


if __name__ == "__main__":
    main()
