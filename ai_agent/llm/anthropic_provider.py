"""
Anthropic Provider - Anthropic Claude integration.
"""

from typing import Any, AsyncIterator, Dict, List, Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from ai_agent.config.llm_config import LLMConfig
from ai_agent.config.settings import get_settings
from ai_agent.core.exceptions import LLMError, MissingAPIKeyError
from ai_agent.core.logger import get_logger
from ai_agent.llm.base_llm import BaseLLM

logger = get_logger(__name__)


class AnthropicProvider(BaseLLM):
    """Anthropic Claude LLM provider implementation."""

    def __init__(self, config: Optional[LLMConfig] = None):
        default_config = LLMConfig(model="claude-3-5-sonnet-20241022")
        super().__init__(config or default_config)
        self.settings = get_settings()

        if not self.settings.anthropic_api_key:
            raise MissingAPIKeyError("Anthropic")

        self._init_client()

    def _init_client(self) -> None:
        """Initialize the Anthropic client."""
        try:
            from anthropic import AsyncAnthropic
            from langchain_anthropic import ChatAnthropic

            self.anthropic_client = AsyncAnthropic(api_key=self.settings.anthropic_api_key)
            self.langchain_client = ChatAnthropic(
                model=self.config.model,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                api_key=self.settings.anthropic_api_key,
            )

        except ImportError:
            raise LLMError("Anthropic packages not installed. Run: pip install anthropic langchain-anthropic")

    @property
    def model_name(self) -> str:
        """Get the model name."""
        return self.config.model

    async def generate(
        self,
        messages: List[BaseMessage],
        **kwargs,
    ) -> str:
        """Generate a response from Claude."""
        try:
            response = await self.langchain_client.ainvoke(messages)
            return response.content

        except Exception as e:
            self.logger.error(f"Anthropic generation failed: {e}")
            raise LLMError(f"Anthropic API error: {str(e)}")

    async def generate_stream(
        self,
        messages: List[BaseMessage],
        **kwargs,
    ) -> AsyncIterator[str]:
        """Generate a streaming response from Claude."""
        try:
            system_message = None
            chat_messages = []

            for msg in messages:
                if isinstance(msg, SystemMessage):
                    system_message = msg.content
                elif isinstance(msg, HumanMessage):
                    chat_messages.append({"role": "user", "content": msg.content})
                elif isinstance(msg, AIMessage):
                    chat_messages.append({"role": "assistant", "content": msg.content})

            async with self.anthropic_client.messages.stream(
                model=self.config.model,
                max_tokens=kwargs.get("max_tokens", self.config.max_tokens),
                system=system_message or "",
                messages=chat_messages,
            ) as stream:
                async for text in stream.text_stream:
                    yield text

        except Exception as e:
            self.logger.error(f"Anthropic streaming failed: {e}")
            raise LLMError(f"Anthropic streaming error: {str(e)}")

    async def generate_with_tools(
        self,
        messages: List[BaseMessage],
        tools: List[Dict[str, Any]],
        **kwargs,
    ) -> Dict[str, Any]:
        """Generate a response with tool calling support."""
        try:
            system_message = None
            chat_messages = []

            for msg in messages:
                if isinstance(msg, SystemMessage):
                    system_message = msg.content
                elif isinstance(msg, HumanMessage):
                    chat_messages.append({"role": "user", "content": msg.content})
                elif isinstance(msg, AIMessage):
                    chat_messages.append({"role": "assistant", "content": msg.content})

            # Convert tools to Anthropic format
            anthropic_tools = [
                {
                    "name": tool["function"]["name"],
                    "description": tool["function"]["description"],
                    "input_schema": tool["function"]["parameters"],
                }
                for tool in tools
            ]

            response = await self.anthropic_client.messages.create(
                model=self.config.model,
                max_tokens=self.config.max_tokens,
                system=system_message or "",
                messages=chat_messages,
                tools=anthropic_tools,
            )

            result = {
                "content": "",
                "tool_calls": [],
                "finish_reason": response.stop_reason,
            }

            for block in response.content:
                if block.type == "text":
                    result["content"] = block.text
                elif block.type == "tool_use":
                    result["tool_calls"].append({
                        "id": block.id,
                        "name": block.name,
                        "arguments": block.input,
                    })

            return result

        except Exception as e:
            self.logger.error(f"Anthropic tool calling failed: {e}")
            raise LLMError(f"Anthropic tool calling error: {str(e)}")
