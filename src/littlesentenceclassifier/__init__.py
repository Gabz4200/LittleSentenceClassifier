r"""minSentenceClassifier: Hybrid LIVConv + minGRU Sentence Classifier & Regressor.

Public API:
    from littlesentenceclassifier import (
        ClassifierConfig, TrainingConfig,
        get_binary_sentiment_configs, get_binary_sentiment_hnet_ablation_configs,
        get_six_class_configs, get_humor_regression_configs,
        minSentenceClassifier, run_training_pipeline,
        WordTokenizer, ByteTokenizer, build_dataloaders_from_hf,
    )

The `littlesentenceclassifier` console script runs the multi-stage smoke tests.
"""

from .cli import main, run_smoke_tests
from .config import (
    ClassifierConfig,
    TrainingConfig,
    get_binary_sentiment_configs,
    get_binary_sentiment_hnet_ablation_configs,
    get_humor_regression_configs,
    get_six_class_configs,
)
from .data import (
    ByteTokenizer,
    TokenizedSequenceDataset,
    WordTokenizer,
    build_dataloaders_from_hf,
    collate_padded_batch,
)
from .models import (
    AttentivePooler,
    DynamicChunker,
    HybridBackboneBlock,
    PredictionMLP,
    minSentenceClassifier,
)
from .training import run_training_pipeline

__all__ = [
    "AttentivePooler",
    "ByteTokenizer",
    "ClassifierConfig",
    "DynamicChunker",
    "HybridBackboneBlock",
    "PredictionMLP",
    "TokenizedSequenceDataset",
    "TrainingConfig",
    "WordTokenizer",
    "build_dataloaders_from_hf",
    "collate_padded_batch",
    "get_binary_sentiment_configs",
    "get_binary_sentiment_hnet_ablation_configs",
    "get_humor_regression_configs",
    "get_six_class_configs",
    "main",
    "minSentenceClassifier",
    "run_smoke_tests",
    "run_training_pipeline",
]
