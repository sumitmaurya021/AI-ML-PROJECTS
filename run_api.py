"""
FastAPI server start karo.
Usage:
    python run_api.py
    python run_api.py --port 8080 --provider ollama
"""

import argparse
import os
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--provider", default="groq")
    parser.add_argument("--model", default=None)
    parser.add_argument("--reload", action="store_true", default=True)
    args = parser.parse_args()

    os.environ["LLM_PROVIDER"] = args.provider
    if args.model:
        os.environ["MODEL_NAME"] = args.model

    print(f"Starting API server at http://{args.host}:{args.port}")
    print(f"Docs available at http://localhost:{args.port}/docs")

    cmd = [
        sys.executable, "-m", "uvicorn",
        "deploy.api:app",
        "--host", args.host,
        "--port", str(args.port),
    ]
    if args.reload:
        cmd.append("--reload")

    subprocess.run(cmd)


if __name__ == "__main__":
    main()
