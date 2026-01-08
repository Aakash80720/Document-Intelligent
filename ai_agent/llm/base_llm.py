"""
Base LLM - Abstract LLM interface.
"""

from abc import ABC, abstractmethod
from typing import Any, AsyncIterator, Dict, List, Optional

from langchain_core.messages import BaseMessage

from ai_agent.config.llm_config import LLMConfig
from ai_agent.core.logger import get_logger

logger = get_logger(__name__)


class BaseLLM(ABC):
    """Abstract base class for LLM providers."""

    def __init__(self, config: LLMConfig):
        self.config = config
        self.logger = get_logger(__name__)

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Get the model name."""
        pass

    @abstractmethod
    async def generate(
        self,
        messages: List[BaseMessage],
        **kwargs,
    ) -> str:
        """Generate a response from the model."""
        pass

    @abstractmethod
    async def generate_stream(
        self,
        messages: List[BaseMessage],
        **kwargs,
    ) -> AsyncIterator[str]:
        """Generate a streaming response from the model."""
        pass

    @abstractmethod
    async def generate_with_tools(
        self,
        messages: List[BaseMessage],
        tools: List[Dict[str, Any]],
        **kwargs,
    ) -> Dict[str, Any]:
        """Generate a response with tool calling support."""
        pass

    def _merge_config(self, **kwargs) -> Dict[str, Any]:
        """Merge runtime kwargs with default config."""
        config_dict = self.config.to_dict()
        config_dict.update(kwargs)
        return config_dict
