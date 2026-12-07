"""llm-eval-harness: deterministic checks for LLM answers, with planted-flaw validation."""
from .adapters import CallableAdapter, ModelAdapter, OpenAICompatibleAdapter, build_prompt
from .checks import CheckResult, run_check, score_item
from .golden import load_golden
from .mock_models import MockModel
from .runner import run_model
from .stats import bootstrap_ci, detection_metrics, pass_rates_by_category

__all__ = [
    "CallableAdapter", "ModelAdapter", "OpenAICompatibleAdapter", "build_prompt",
    "CheckResult", "run_check", "score_item", "load_golden", "MockModel",
    "run_model", "bootstrap_ci", "detection_metrics", "pass_rates_by_category",
]
__version__ = "1.0.0"
