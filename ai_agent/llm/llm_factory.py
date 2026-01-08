"""
LLM Factory - Factory for LLM provider creation.
"""

from typing import Optional

from ai_agent.config.llm_config import LLMConfig, LLMProvider, DEFAULT_LLM_CONFIG
from ai_agent.core.exceptions import ConfigurationError
from ai_agent.core.logger import get_logger
from ai_agent.llm.base_llm import BaseLLM
from ai_agent.llm.openai_provider import OpenAIProvider
from ai_agent.llm.anthropic_provider import AnthropicProvider
from ai_agent.llm.local_provider import OllamaProvider

logger = get_logger(__name__)


class LLMFactory:
    """Factory for creating LLM provider instances."""

    _providers = {
        LLMProvider.OPENAI: OpenAIProvider,
        LLMProvider.ANTHROPIC: AnthropicProvider,
        LLMProvider.OLLAMA: OllamaProvider,
    }

    @classmethod
    def create(
        cls,
        provider: LLMProvider = LLMProvider.OPENAI,
        config: Optional[LLMConfig] = None,
        **kwargs,
    ) -> BaseLLM:
        """
        Create an LLM provider instance.

        Args:
            provider: The LLM provider type
            config: Optional LLM configuration
            **kwargs: Additional provider-specific arguments

        Returns:
            Configured LLM provider instance
        """
        provider_class = cls._providers.get(provider)

        if provider_class is None:
            raise ConfigurationError(f"Unsupported LLM provider: {provider}")

        try:
            if config:
                config.provider = provider

            return provider_class(config=config, **kwargs)

        except Exception as e:
            logger.error(f"Failed to create LLM provider {provider}: {e}")
            raise ConfigurationError(f"Failed to create LLM provider: {str(e)}")

    @classmethod
    def create_openai(cls, config: Optional[LLMConfig] = None) -> OpenAIProvider:
        """Create an OpenAI provider."""
        return cls.create(LLMProvider.OPENAI, config)

    @classmethod
    def create_anthropic(cls, config: Optional[LLMConfig] = None) -> AnthropicProvider:
        """Create an Anthropic provider."""
        return cls.create(LLMProvider.ANTHROPIC, config)

    @classmethod
    def create_ollama(
        cls,
        config: Optional[LLMConfig] = None,
        base_url: Optional[str] = None,
    ) -> OllamaProvider:
        """Create an Ollama provider."""
        return cls.create(LLMProvider.OLLAMA, config, base_url=base_url)

    @classmethod
    def register_provider(
        cls,
        provider_type: LLMProvider,
        provider_class: type,
    ) -> None:
        """Register a custom LLM provider."""
        cls._providers[provider_type] = provider_class
        logger.info(f"Registered custom LLM provider: {provider_type}")

    @classmethod
    def get_default(cls) -> BaseLLM:
        """Get the default LLM provider (OpenAI)."""
        return cls.create(LLMProvider.OPENAI, DEFAULT_LLM_CONFIG)
