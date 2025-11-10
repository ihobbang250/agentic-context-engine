"""
Financial Regime Classification with ACE

This example demonstrates how to use ACE for financial regime classification:
1. Start with sample stock data with multiple features
2. Learn to select the most informative 10 features
3. Improve regime prediction accuracy through playbook evolution
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
from typing import List
import random

from ace.financial import (
    FinancialSample,
    RegimeClassificationEnvironment,
    FINANCIAL_GENERATOR_PROMPT,
    FINANCIAL_REFLECTOR_PROMPT,
    FINANCIAL_CURATOR_PROMPT,
)
from ace.financial.financial_prompts import (
    format_generator_prompt,
    format_reflector_prompt,
    format_curator_prompt,
)
from ace.adaptation import OfflineAdapter, Sample
from ace.playbook import Playbook
from ace.llm import DummyLLMClient
from ace.roles import Generator, Reflector, Curator
from rich.console import Console
from rich.panel import Panel
from rich.table import Table


console = Console()


def create_sample_financial_data() -> List[FinancialSample]:
    """
    Create sample financial data with various features and regime labels.

    In a real application, you would load this from market data.
    """
    samples = [
        # Bull regime samples
        FinancialSample(
            symbol="AAPL",
            timestamp="2024-01-15",
            features={
                "price_change_1d": 2.5,
                "price_change_5d": 8.3,
                "price_change_20d": 15.2,
                "rsi_14": 68.5,
                "macd": 1.8,
                "macd_signal": 1.2,
                "volume_ratio": 1.4,
                "atr_14": 2.1,
                "bollinger_width": 0.08,
                "moving_avg_20": 175.2,
                "moving_avg_50": 168.5,
                "moving_avg_200": 155.8,
                "vwap": 176.3,
                "obv": 45000000,
                "adx": 32.5,
                "cci": 125.3,
                "stoch_k": 75.2,
                "stoch_d": 72.8,
                "williams_r": -22.5,
                "momentum_10": 12.5,
            },
            regime_label="bull",
            metadata={"sector": "Technology", "market_cap": "large"},
        ),
        FinancialSample(
            symbol="MSFT",
            timestamp="2024-01-16",
            features={
                "price_change_1d": 1.8,
                "price_change_5d": 6.5,
                "price_change_20d": 12.8,
                "rsi_14": 72.3,
                "macd": 2.1,
                "macd_signal": 1.5,
                "volume_ratio": 1.6,
                "atr_14": 3.2,
                "bollinger_width": 0.09,
                "moving_avg_20": 385.7,
                "moving_avg_50": 375.2,
                "moving_avg_200": 358.3,
                "vwap": 387.5,
                "obv": 52000000,
                "adx": 35.8,
                "cci": 145.7,
                "stoch_k": 82.5,
                "stoch_d": 78.3,
                "williams_r": -15.2,
                "momentum_10": 15.3,
            },
            regime_label="bull",
            metadata={"sector": "Technology", "market_cap": "large"},
        ),
        # Bear regime samples
        FinancialSample(
            symbol="XOM",
            timestamp="2024-02-20",
            features={
                "price_change_1d": -2.1,
                "price_change_5d": -7.5,
                "price_change_20d": -12.3,
                "rsi_14": 32.5,
                "macd": -1.5,
                "macd_signal": -0.8,
                "volume_ratio": 1.8,
                "atr_14": 2.8,
                "bollinger_width": 0.11,
                "moving_avg_20": 98.5,
                "moving_avg_50": 102.3,
                "moving_avg_200": 108.7,
                "vwap": 97.8,
                "obv": -35000000,
                "adx": 38.5,
                "cci": -132.5,
                "stoch_k": 22.5,
                "stoch_d": 25.8,
                "williams_r": -82.3,
                "momentum_10": -8.7,
            },
            regime_label="bear",
            metadata={"sector": "Energy", "market_cap": "large"},
        ),
        # Sideways regime sample
        FinancialSample(
            symbol="KO",
            timestamp="2024-03-10",
            features={
                "price_change_1d": 0.2,
                "price_change_5d": -0.5,
                "price_change_20d": 1.2,
                "rsi_14": 48.5,
                "macd": 0.1,
                "macd_signal": 0.08,
                "volume_ratio": 0.95,
                "atr_14": 0.8,
                "bollinger_width": 0.04,
                "moving_avg_20": 58.5,
                "moving_avg_50": 58.7,
                "moving_avg_200": 58.2,
                "vwap": 58.6,
                "obv": 1000000,
                "adx": 18.5,
                "cci": 5.3,
                "stoch_k": 52.3,
                "stoch_d": 50.8,
                "williams_r": -48.5,
                "momentum_10": 0.5,
            },
            regime_label="sideways",
            metadata={"sector": "Consumer Staples", "market_cap": "large"},
        ),
        # Volatile regime sample
        FinancialSample(
            symbol="TSLA",
            timestamp="2024-04-05",
            features={
                "price_change_1d": -4.2,
                "price_change_5d": 8.5,
                "price_change_20d": -2.3,
                "rsi_14": 55.8,
                "macd": 0.5,
                "macd_signal": 0.3,
                "volume_ratio": 2.1,
                "atr_14": 12.5,
                "bollinger_width": 0.18,
                "moving_avg_20": 175.5,
                "moving_avg_50": 178.3,
                "moving_avg_200": 172.8,
                "vwap": 176.2,
                "obv": 15000000,
                "adx": 25.5,
                "cci": 28.5,
                "stoch_k": 58.5,
                "stoch_d": 45.2,
                "williams_r": -42.5,
                "momentum_10": 3.5,
            },
            regime_label="volatile",
            metadata={"sector": "Consumer Discretionary", "market_cap": "large"},
        ),
    ]
    return samples


class FinancialGenerator(Generator):
    """Custom Generator for financial regime classification."""

    def __init__(self, llm_client, feature_count: int = 10):
        super().__init__(llm_client)
        self.feature_count = feature_count

    def generate(self, sample: Sample, playbook: Playbook) -> str:
        """Generate regime prediction with feature selection."""
        financial_sample: FinancialSample = sample.metadata["financial_sample"]

        # Format feature list
        feature_lines = []
        for name, value in sorted(financial_sample.features.items()):
            feature_lines.append(f"  - {name}: {value:.4f}")
        feature_list = "\n".join(feature_lines)

        # Format playbook
        playbook_content = playbook.as_prompt() if playbook.bullets else "*No strategies yet*"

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
        response = self.llm_client.generate(prompt)
        return response


class FinancialReflector(Reflector):
    """Custom Reflector for financial regime analysis."""

    def reflect(
        self,
        sample: Sample,
        generator_output: str,
        playbook: Playbook,
        feedback: str,
    ) -> str:
        """Analyze what went right or wrong in regime prediction."""
        financial_sample: FinancialSample = sample.metadata["financial_sample"]

        # Parse generator output
        try:
            output_data = json.loads(generator_output)
        except:
            # Try to extract JSON
            import re
            match = re.search(r'\{.*\}', generator_output, re.DOTALL)
            if match:
                output_data = json.loads(match.group(0))
            else:
                output_data = {}

        predicted_regime = output_data.get("regime_prediction", "unknown")
        selected_features = output_data.get("selected_features", [])
        reasoning = output_data.get("reasoning", "")

        # Format playbook
        playbook_content = playbook.as_prompt() if playbook.bullets else "*No strategies yet*"

        # Create prompt
        prompt = format_reflector_prompt(
            symbol=financial_sample.symbol,
            timestamp=financial_sample.timestamp,
            ground_truth=financial_sample.regime_label,
            predicted_regime=predicted_regime,
            selected_features=selected_features,
            reasoning=reasoning,
            feedback=feedback,
            playbook=playbook_content,
        )

        # Get LLM response
        response = self.llm_client.generate(prompt)
        return response


class FinancialCurator(Curator):
    """Custom Curator for financial strategy playbook."""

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
    """Run the financial regime classification ACE demo."""
    console.print(Panel.fit(
        "[bold cyan]Financial Regime Classification with ACE[/bold cyan]\n\n"
        "This demo shows how ACE learns to:\n"
        "1. Select the most informative features\n"
        "2. Recognize market regime patterns\n"
        "3. Improve prediction accuracy over time",
        border_style="cyan"
    ))

    # Create sample data
    console.print("\n[bold]Creating sample financial data...[/bold]")
    financial_samples = create_sample_financial_data()

    # Display samples
    table = Table(title="Sample Data")
    table.add_column("Symbol", style="cyan")
    table.add_column("Timestamp")
    table.add_column("Features")
    table.add_column("Regime", style="bold")

    for fs in financial_samples:
        table.add_row(
            fs.symbol,
            fs.timestamp,
            str(len(fs.features)),
            fs.regime_label
        )
    console.print(table)

    # Convert to ACE samples
    samples = []
    for fs in financial_samples:
        sample = Sample(
            question=f"Predict the market regime for {fs.symbol} on {fs.timestamp}",
            context="",
            ground_truth=fs.regime_label,
            metadata={"financial_sample": fs}
        )
        samples.append(sample)

    # Setup ACE components
    console.print("\n[bold]Setting up ACE components...[/bold]")

    # Note: Using DummyLLMClient for demo. Replace with real LLM client for actual use.
    llm_client = DummyLLMClient(
        responses={
            "default": json.dumps({
                "selected_features": [
                    "price_change_20d", "rsi_14", "macd", "volume_ratio",
                    "atr_14", "moving_avg_20", "adx", "stoch_k", "momentum_10", "cci"
                ],
                "regime_prediction": "bull",
                "reasoning": "Strong upward momentum with high RSI and positive MACD",
                "referenced_strategies": []
            })
        }
    )

    generator = FinancialGenerator(llm_client, feature_count=10)
    reflector = FinancialReflector(llm_client)
    curator = FinancialCurator(llm_client)
    environment = RegimeClassificationEnvironment(
        valid_regimes=["bull", "bear", "sideways", "volatile"],
        require_feature_count=10
    )

    # Create adapter
    adapter = OfflineAdapter(
        generator=generator,
        reflector=reflector,
        curator=curator,
        environment=environment,
        playbook=Playbook()
    )

    console.print("[green]✓[/green] Components initialized")
    console.print(f"[dim]Using {type(llm_client).__name__} (replace with real LLM for production)[/dim]")

    # Run adaptation
    console.print("\n[bold]Running ACE adaptation loop...[/bold]")
    console.print("[dim]This will iterate through samples and evolve the playbook[/dim]\n")

    adapter.adapt(
        samples=samples,
        epochs=2,  # Run through data twice
        curate_every=2,  # Update playbook every 2 samples
    )

    # Show final playbook
    console.print("\n" + "="*80)
    console.print(Panel.fit(
        "[bold green]Adaptation Complete![/bold green]\n\n"
        "The playbook has been updated based on the financial samples.",
        border_style="green"
    ))

    if adapter.playbook.bullets:
        console.print("\n[bold]Final Playbook:[/bold]\n")
        console.print(adapter.playbook.as_prompt())
    else:
        console.print("\n[yellow]Note: Playbook is empty (DummyLLMClient doesn't produce real updates)[/yellow]")
        console.print("[dim]Replace with a real LLM client to see actual learning[/dim]")

    # Show statistics
    console.print("\n[bold]Adaptation Statistics:[/bold]")
    stats_table = Table(show_header=False)
    stats_table.add_column("Metric", style="cyan")
    stats_table.add_column("Value")

    stats_table.add_row("Total Samples", str(len(samples)))
    stats_table.add_row("Epochs", "2")
    stats_table.add_row("Final Playbook Size", str(len(adapter.playbook.bullets)))

    console.print(stats_table)

    console.print("\n[bold green]✓ Demo complete![/bold green]")
    console.print("\n[bold]Next steps:[/bold]")
    console.print("1. Replace DummyLLMClient with a real LLM (e.g., OpenAI, Anthropic)")
    console.print("2. Load real financial data with more samples")
    console.print("3. Adjust feature_count and valid_regimes as needed")
    console.print("4. Run multiple epochs to see playbook evolution")


if __name__ == "__main__":
    main()
