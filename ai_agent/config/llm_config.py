"""
LLM configuration - models, parameters, API settings.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional


class LLMProvider(str, Enum):
    """Supported LLM providers."""
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    OLLAMA = "ollama"


class OpenAIModel(str, Enum):
    """OpenAI model options."""
    GPT_4O = "gpt-4o"
    GPT_4O_MINI = "gpt-4o-mini"
    GPT_4_TURBO = "gpt-4-turbo"
    GPT_35_TURBO = "gpt-3.5-turbo"


class EmbeddingModel(str, Enum):
    """Embedding model options."""
    OPENAI_SMALL = "text-embedding-3-small"
    OPENAI_LARGE = "text-embedding-3-large"
    OPENAI_ADA = "text-embedding-ada-002"


@dataclass
class LLMConfig:
    """Configuration for LLM instances."""
    
    provider: LLMProvider = LLMProvider.OPENAI
    model: str = OpenAIModel.GPT_4O.value
    temperature: float = 0.0
    max_tokens: int = 4096
    top_p: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    timeout: int = 60
    max_retries: int = 3
    streaming: bool = False
    extra_params: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary for LLM initialization."""
        return {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p,
            "frequency_penalty": self.frequency_penalty,
            "presence_penalty": self.presence_penalty,
            "timeout": self.timeout,
            "max_retries": self.max_retries,
            **self.extra_params,
        }


@dataclass
class EmbeddingConfig:
    """Configuration for embedding models."""
    
    provider: LLMProvider = LLMProvider.OPENAI
    model: str = EmbeddingModel.OPENAI_SMALL.value
    dimensions: Optional[int] = None
    batch_size: int = 100
    timeout: int = 60
    max_retries: int = 3

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary for embedding initialization."""
        config = {
            "model": self.model,
            "timeout": self.timeout,
            "max_retries": self.max_retries,
        }
        if self.dimensions:
            config["dimensions"] = self.dimensions
        return config


# Default configurations
DEFAULT_LLM_CONFIG = LLMConfig()
DEFAULT_EMBEDDING_CONFIG = EmbeddingConfig()

# Agent-specific configurations
RETRIEVAL_AGENT_LLM_CONFIG = LLMConfig(
    model=OpenAIModel.GPT_4O.value,
    temperature=0.0,
    max_tokens=2048,
)

WEB_RESEARCH_AGENT_LLM_CONFIG = LLMConfig(
    model=OpenAIModel.GPT_4O.value,
    temperature=0.3,
    max_tokens=4096,
)

ANALYSIS_AGENT_LLM_CONFIG = LLMConfig(
    model=OpenAIModel.GPT_4O.value,
    temperature=0.1,
    max_tokens=4096,
)

ORCHESTRATOR_LLM_CONFIG = LLMConfig(
    model=OpenAIModel.GPT_4O.value,
    temperature=0.0,
    max_tokens=1024,
)
