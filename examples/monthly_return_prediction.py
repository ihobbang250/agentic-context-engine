"""
Monthly Return Prediction with ACE

This example demonstrates how to use ACE for monthly return prediction:
1. Load real stock data from JSON file
2. Learn to select the most informative features
3. Improve return prediction accuracy through playbook evolution
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
from typing import List

from ace.financial import (
    FinancialSample,
    ReturnPredictionEnvironment,
    load_monthly_features_from_json,
    summarize_dataset,
    format_generator_prompt,
    format_reflector_prompt,
    format_curator_prompt,
)
from ace.adaptation import OfflineAdapter, Sample
from ace.playbook import Playbook
from ace.llm import DummyLLMClient
from ace.roles import Generator, Reflector, Curator


class ReturnGenerator(Generator):
    """Custom Generator for monthly return prediction."""

    def __init__(self, llm_client, feature_count: int = 10):
        super().__init__(llm_client)
        self.feature_count = feature_count

    def generate(
        self,
        *,
        question: str,
        context: Optional[str],
        playbook: Playbook,
        reflection: Optional[str] = None,
        **kwargs
    ) -> str:
        """Generate return prediction with feature selection."""
        # Extract financial sample from kwargs
        financial_sample: FinancialSample = kwargs.get("financial_sample")
        if not financial_sample:
            raise ValueError("financial_sample must be provided in kwargs")

        # Format feature list
        feature_lines = []
        for name, value in sorted(financial_sample.features.items()):
            if isinstance(value, list):
                feature_lines.append(f"  - {name}: [list of {len(value)} returns]")
            else:
                feature_lines.append(f"  - {name}: {value:.6f}")
        feature_list = "\n".join(feature_lines)

        # Format playbook
        playbook_content = playbook.as_prompt() if playbook.bullets else ""

        # Create prompt
        prompt = format_generator_prompt(
            symbol=financial_sample.symbol,
            timestamp=financial_sample.timestamp,
            feature_list=feature_list,
            total_features=len(financial_sample.features),
            feature_count=self.feature_count,
            playbook_content=playbook_content,
        )

        # Get LLM response
        response = self.llm.generate(prompt)

        # Wrap in GeneratorOutput format expected by ACE
        # The base class expects GeneratorOutput but we return string
        # which gets wrapped by AdapterBase
        return response


class ReturnReflector(Reflector):
    """Custom Reflector for return prediction analysis."""

    def reflect(
        self,
        sample: Sample,
        generator_output: str,
        playbook: Playbook,
        feedback: str,
    ) -> str:
        """Analyze what went right or wrong in return prediction."""
        financial_sample: FinancialSample = sample.metadata["financial_sample"]

        # Parse generator output
        try:
            output_data = json.loads(generator_output)
        except:
            # Try to extract JSON
            import re
            match = re.search(r'\{.*\}', generator_output, re.DOTALL)
            if match:
                try:
                    output_data = json.loads(match.group(0))
                except:
                    output_data = {}
            else:
                output_data = {}

        predicted_return = output_data.get("predicted_return", 0.0)
        selected_features = output_data.get("selected_features", [])
        reasoning = output_data.get("reasoning", "")

        # Format playbook
        playbook_content = playbook.as_prompt() if playbook.bullets else ""

        # Create prompt
        prompt = format_reflector_prompt(
            symbol=financial_sample.symbol,
            timestamp=financial_sample.timestamp,
            actual_return=financial_sample.target_return,
            predicted_return=predicted_return,
            selected_features=selected_features,
            reasoning=reasoning,
            feedback=feedback,
            playbook=playbook_content,
        )

        # Get LLM response
        response = self.llm_client.generate(prompt)
        return response


class ReturnCurator(Curator):
    """Custom Curator for return prediction playbook."""

    def curate(
        self,
        reflections: List[str],
        playbook: Playbook,
        performance_summary: str,
    ) -> str:
        """Decide how to update the playbook based on reflections."""
        # Summarize recent reflections
        reflections_summary = "\n\n---\n\n".join(reflections[-3:])  # Last 3 reflections

        # Format playbook
        playbook_content = playbook.as_prompt() if playbook.bullets else "*Empty playbook*"

        # Create prompt
        prompt = format_curator_prompt(
            playbook=playbook_content,
            reflections_summary=reflections_summary,
            performance_context=performance_summary,
        )

        # Get LLM response
        response = self.llm_client.generate(prompt)
        return response


def main():
    """Run the monthly return prediction ACE demo."""
    print("="*80)
    print("Monthly Return Prediction with ACE")
    print("="*80)
    print()

    # Load data from JSON file
    json_path = Path(__file__).parent.parent / "aapl_monthly_features.json"

    if not json_path.exists():
        print(f"ERROR: Data file not found: {json_path}")
        print()
        print("Please create the file 'aapl_monthly_features.json' in the repository root.")
        print("Expected format:")
        print('{')
        print('  "ticker": "AAPL",')
        print('  "data": [')
        print('    {')
        print('      "date": "2010-03-31",')
        print('      "returns_20d": [...],')
        print('      "monthly_return": 0.1137,')
        print('      ...')
        print('    },')
        print('    ...')
        print('  ]')
        print('}')
        return

    print(f"Loading data from: {json_path}")
    try:
        financial_samples = load_monthly_features_from_json(
            str(json_path),
            max_samples=20  # Limit to first 20 samples for demo
        )
    except Exception as e:
        print(f"ERROR loading data: {e}")
        return

    # Display dataset summary
    print()
    print(summarize_dataset(financial_samples))
    print()

    # Convert to ACE samples
    samples = []
    for fs in financial_samples:
        sample = Sample(
            question=f"Predict the monthly return for {fs.symbol} on {fs.timestamp}",
            context="",
            ground_truth=str(fs.target_return),
            metadata={"financial_sample": fs}
        )
        samples.append(sample)

    # Setup ACE components
    print("Setting up ACE components...")
    print()

    # Note: Using DummyLLMClient for demo. Replace with real LLM client for actual use.
    llm_client = DummyLLMClient(
        responses={
            "default": json.dumps({
                "selected_features": [
                    "realized_volatility_20d", "volatility_ratio", "avg_volume_20d",
                    "priceEarningsRatio", "returnOnEquity", "fed_funds_rate",
                    "inflation_rate", "unemployment_rate", "consumer_sentiment",
                    "industrial_production"
                ],
                "predicted_return": 0.05,
                "reasoning": "Moderate volatility with improving fundamentals suggests positive return",
                "referenced_strategies": []
            })
        }
    )

    generator = ReturnGenerator(llm_client, feature_count=10)
    reflector = ReturnReflector(llm_client)
    curator = ReturnCurator(llm_client)
    environment = ReturnPredictionEnvironment(
        require_feature_count=10,
        tolerance_threshold=0.02  # 2% tolerance
    )

    # Create adapter
    adapter = OfflineAdapter(
        generator=generator,
        reflector=reflector,
        curator=curator,
        playbook=Playbook()
    )

    print("✓ Components initialized")
    print(f"  Using {type(llm_client).__name__} (replace with real LLM for production)")
    print()

    # Run adaptation
    print("Running ACE adaptation loop...")
    print("="*80)
    print()

    results = adapter.run(
        samples=samples,
        environment=environment,
        epochs=2,  # Run through data twice
    )

    # Show final playbook
    print()
    print("="*80)
    print("Adaptation Complete!")
    print("="*80)
    print()

    if adapter.playbook.bullets:
        print("Final Playbook:")
        print()
        print(adapter.playbook.as_prompt())
    else:
        print("Note: Playbook is empty (DummyLLMClient doesn't produce real updates)")
        print("Replace with a real LLM client to see actual learning")

    print()
    print("Adaptation Statistics:")
    print(f"  Total Samples: {len(samples)}")
    print(f"  Epochs: 2")
    print(f"  Final Playbook Size: {len(adapter.playbook.bullets)} strategies")

    print()
    print("✓ Demo complete!")
    print()
    print("Next steps:")
    print("1. Replace DummyLLMClient with a real LLM (e.g., OpenAI, Anthropic)")
    print("2. Use full dataset (remove max_samples limit)")
    print("3. Adjust feature_count and tolerance_threshold as needed")
    print("4. Run multiple epochs to see playbook evolution")
    print("5. Save learned playbook: adapter.playbook.save_json('playbook.json')")


if __name__ == "__main__":
    main()
