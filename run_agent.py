"""
Agent chalao — terminal me direct.
Pehle .env file me GROQ_API_KEY set karo (groq.com pe free signup).

Usage:
    python run_agent.py                      # Default: Groq + LLaMA 3
    python run_agent.py --provider ollama    # Local Ollama
    python run_agent.py --provider groq --model llama-3.3-70b-versatile
"""

import argparse
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Always load .env from project root
load_dotenv(Path(__file__).parent / ".env", override=True)

def main():
    parser = argparse.ArgumentParser(description="Run AI Agent")
    parser.add_argument("--provider", default="groq",
                        choices=["groq", "ollama", "huggingface"])
    parser.add_argument("--model", default=None)
    parser.add_argument("--system", default=None, help="Custom system prompt")
    parser.add_argument("--vector-memory", action="store_true",
                        help="Enable long-term vector memory")
    args = parser.parse_args()

    if args.provider == "groq" and not os.getenv("GROQ_API_KEY"):
        print("ERROR: GROQ_API_KEY not set.")
        print("1. Go to https://console.groq.com")
        print("2. Sign up (free)")
        print("3. Create API key")
        print("4. Copy .env.example to .env and add your key")
        sys.exit(1)

    from agent.agent import Agent
    agent = Agent(
        provider=args.provider,
        model=args.model,
        system_prompt=args.system,
        enable_vector_memory=args.vector_memory,
    )
    agent.run_interactive()


if __name__ == "__main__":
    main()
