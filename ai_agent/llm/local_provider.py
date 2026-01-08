"""
Local LLM Provider - Ollama/Local model integration.
"""

from typing import Any, AsyncIterator, Dict, List, Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from ai_agent.config.llm_config import LLMConfig
from ai_agent.config.settings import get_settings
from ai_agent.core.exceptions import LLMError, LLMConnectionError
from ai_agent.core.logger import get_logger
from ai_agent.llm.base_llm import BaseLLM

logger = get_logger(__name__)


class OllamaProvider(BaseLLM):
    """Ollama local LLM provider implementation."""

    def __init__(
        self,
        config: Optional[LLMConfig] = None,
        base_url: Optional[str] = None,
    ):
        default_config = LLMConfig(model="llama3.2")
        super().__init__(config or default_config)
        self.settings = get_settings()
        self.base_url = base_url or self.settings.ollama_base_url

        self._init_client()

    def _init_client(self) -> None:
        """Initialize the Ollama client."""
        try:
            from langchain_community.chat_models import ChatOllama
            import httpx

            # Verify Ollama is running
            self.langchain_client = ChatOllama(
                model=self.config.model,
                base_url=self.base_url,
                temperature=self.config.temperature,
            )

        except ImportError:
            raise LLMError("langchain-community not installed. Run: pip install langchain-community")
        except Exception as e:
            self.logger.warning(f"Ollama initialization warning: {e}")

    @property
    def model_name(self) -> str:
        """Get the model name."""
        return self.config.model

    async def generate(
        self,
        messages: List[BaseMessage],
        **kwargs,
    ) -> str:
        """Generate a response from local model."""
        try:
            response = await self.langchain_client.ainvoke(messages)
            return response.content

        except Exception as e:
            self.logger.error(f"Ollama generation failed: {e}")
            if "Connection" in str(e):
                raise LLMConnectionError("Ollama", str(e))
            raise LLMError(f"Ollama error: {str(e)}")

    async def generate_stream(
        self,
        messages: List[BaseMessage],
        **kwargs,
    ) -> AsyncIterator[str]:
        """Generate a streaming response from local model."""
        try:
            async for chunk in self.langchain_client.astream(messages):
                if chunk.content:
                    yield chunk.content

        except Exception as e:
            self.logger.error(f"Ollama streaming failed: {e}")
            raise LLMError(f"Ollama streaming error: {str(e)}")

    async def generate_with_tools(
        self,
        messages: List[BaseMessage],
        tools: List[Dict[str, Any]],
        **kwargs,
    ) -> Dict[str, Any]:
        """Generate a response with tool calling support."""
        # Ollama has limited tool support, fall back to prompt-based
        self.logger.warning("Tool calling limited in Ollama, using prompt-based approach")

        # Inject tools into system message
        tool_descriptions = "\n".join([
            f"- {t['function']['name']}: {t['function']['description']}"
            for t in tools
        ])

        enhanced_messages = []
        for msg in messages:
            if isinstance(msg, SystemMessage):
                enhanced_content = f"{msg.content}\n\nAvailable tools:\n{tool_descriptions}"
                enhanced_messages.append(SystemMessage(content=enhanced_content))
            else:
                enhanced_messages.append(msg)

        response = await self.generate(enhanced_messages)

        return {
            "content": response,
            "tool_calls": [],
            "finish_reason": "stop",
        }

    async def check_health(self) -> bool:
        """Check if Ollama server is available."""
        try:
            import httpx

            async with httpx.AsyncClient() as client:
                response = await client.get(f"{self.base_url}/api/tags")
                return response.status_code == 200

        except Exception as e:
            self.logger.warning(f"Ollama health check failed: {e}")
            return False

    async def list_models(self) -> List[str]:
        """List available models in Ollama."""
        try:
            import httpx

            async with httpx.AsyncClient() as client:
                response = await client.get(f"{self.base_url}/api/tags")
                if response.status_code == 200:
                    data = response.json()
                    return [m["name"] for m in data.get("models", [])]

        except Exception as e:
            self.logger.warning(f"Failed to list Ollama models: {e}")

        return []
