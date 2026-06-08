"""
AI Agent — ReAct (Reasoning + Acting) loop with tool use.
Uses Groq free API (LLaMA 3) or local Ollama model.

Free options:
  - Groq API: groq.com → free account → 14,400 requests/day
  - Ollama:   ollama.com → local, unlimited
  - HuggingFace Inference API: free (rate limited)
"""

import os
import json
import re
from typing import Optional
from dotenv import load_dotenv

from agent.memory import ShortTermMemory, VectorMemory
from agent.tools import execute_tool, get_tool_schemas, TOOL_REGISTRY

load_dotenv()


class LLMBackend:
    """Pluggable LLM backend — Groq ya Ollama"""

    def __init__(self, provider: str = "groq", model: str = None):
        self.provider = provider

        if provider == "groq":
            try:
                from groq import Groq
                self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
                self.model = model or "meta-llama/llama-4-scout-17b-16e-instruct"
                print(f"LLM Backend: Groq | model: {self.model}")
            except ImportError:
                raise ImportError("pip install groq")

        elif provider == "ollama":
            import urllib.request
            self.base_url = "http://localhost:11434"
            self.model = model or "llama3.2"
            print(f"LLM Backend: Ollama | model: {self.model}")

        elif provider == "huggingface":
            try:
                from huggingface_hub import InferenceClient
                self.client = InferenceClient(
                    model=model or "mistralai/Mistral-7B-Instruct-v0.2",
                    token=os.getenv("HF_TOKEN"),
                )
                self.model = model
                print(f"LLM Backend: HuggingFace | model: {self.model}")
            except ImportError:
                raise ImportError("pip install huggingface_hub")

    def chat(self, messages: list, tools: list = None,
             temperature: float = 0.7, max_tokens: int = 1024) -> dict:
        """
        Returns: {"content": str, "tool_calls": list or None}
        """
        if self.provider == "groq":
            kwargs = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if tools:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = "auto"
            response = self.client.chat.completions.create(**kwargs)
            msg = response.choices[0].message
            return {
                "content": msg.content or "",
                "tool_calls": msg.tool_calls,
            }

        elif self.provider == "ollama":
            import urllib.request
            payload = json.dumps({
                "model": self.model,
                "messages": messages,
                "stream": False,
                "options": {"temperature": temperature},
            }).encode()
            req = urllib.request.Request(
                f"{self.base_url}/api/chat",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req) as resp:
                data = json.loads(resp.read())
            return {
                "content": data["message"]["content"],
                "tool_calls": None,
            }

        elif self.provider == "huggingface":
            prompt = self._messages_to_prompt(messages)
            result = self.client.text_generation(
                prompt, max_new_tokens=max_tokens, temperature=temperature
            )
            return {"content": result, "tool_calls": None}

    def _messages_to_prompt(self, messages: list) -> str:
        parts = []
        for m in messages:
            role = m["role"].upper()
            parts.append(f"[{role}]: {m['content']}")
        parts.append("[ASSISTANT]:")
        return "\n".join(parts)


class Agent:
    """
    ReAct Agent — iterative reasoning + tool execution loop.
    
    Loop:
      1. User message → add to memory
      2. LLM decide kare — direct reply ya tool call
      3. Tool call → execute → result → back to LLM
      4. Final response return karo
    """

    def __init__(self, provider: str = "groq", model: str = None,
                 system_prompt: str = None, max_iterations: int = 5,
                 enable_vector_memory: bool = False):

        self.llm = LLMBackend(provider=provider, model=model)
        self.memory = ShortTermMemory(
            max_messages=20,
            system_prompt=system_prompt,
        )
        self.vector_memory = VectorMemory() if enable_vector_memory else None
        self.tools = get_tool_schemas()
        self.max_iterations = max_iterations
        self.iteration = 0

    def chat(self, user_input: str, verbose: bool = True) -> str:
        """Single turn chat — handles tool calls internally"""
        self.memory.add("user", user_input)
        self.iteration = 0

        # Relevant memories inject karo
        if self.vector_memory:
            related = self.vector_memory.search(user_input)
            if related:
                context = "Relevant past context:\n" + "\n".join(related)
                self.memory.add("system", context)

        final_response = ""

        while self.iteration < self.max_iterations:
            self.iteration += 1

            response = self.llm.chat(
                messages=self.memory.get_messages(),
                tools=self.tools,
                max_tokens=2048,
            )

            # Tool calls hain?
            if response["tool_calls"]:
                # Assistant message with tool_calls — Groq format
                assistant_msg = {
                    "role": "assistant",
                    "content": response["content"] or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in response["tool_calls"]
                    ],
                }
                self.memory.add_raw(assistant_msg)

                for tool_call in response["tool_calls"]:
                    tool_name = tool_call.function.name

                    # Sirf registered tools hi call karo
                    if tool_name not in TOOL_REGISTRY:
                        self.memory.add_raw({
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": f"Tool '{tool_name}' is not available. Available tools: {list(TOOL_REGISTRY.keys())}",
                        })
                        continue

                    try:
                        tool_args = json.loads(tool_call.function.arguments)
                    except json.JSONDecodeError:
                        tool_args = {}

                    if verbose:
                        print(f"\n  🔧 Tool: {tool_name}({json.dumps(tool_args)})")

                    tool_result = execute_tool(tool_name, **tool_args)

                    if verbose:
                        preview = str(tool_result)[:200]
                        print(f"  📤 Result: {preview}{'...' if len(str(tool_result)) > 200 else ''}")

                    self.memory.add_raw({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": str(tool_result),
                    })

            else:
                # Final response
                final_response = response["content"]
                self.memory.add("assistant", final_response)

                if self.vector_memory:
                    self.vector_memory.store_conversation(user_input, final_response)

                break

        return final_response

    def run_interactive(self):
        """Terminal me interactive chat"""
        print("\n" + "=" * 55)
        print("  AI Agent — Interactive Mode")
        print(f"  Backend: {self.llm.provider} | Model: {self.llm.model}")
        print(f"  Tools: {list(TOOL_REGISTRY.keys())}")
        print("  Type 'quit' to exit | 'clear' to reset memory")
        print("=" * 55 + "\n")

        while True:
            try:
                user_input = input("You: ").strip()
                if not user_input:
                    continue
                if user_input.lower() == "quit":
                    break
                if user_input.lower() == "clear":
                    self.memory.clear()
                    print("Memory cleared.\n")
                    continue

                print("\nAgent: ", end="", flush=True)
                response = self.chat(user_input, verbose=True)
                print(response)
                print()

            except KeyboardInterrupt:
                print("\nExiting...")
                break
