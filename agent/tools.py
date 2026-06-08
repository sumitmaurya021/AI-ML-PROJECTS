"""
Agent tools — functions jo AI call kar sakta hai.
Har tool ka ek clear name, description aur schema hona chahiye.
"""

import json
import os
import datetime
import urllib.request
import urllib.parse
from typing import Any


class Tool:
    def __init__(self, name: str, description: str, parameters: dict):
        self.name = name
        self.description = description
        self.parameters = parameters

    def to_dict(self) -> dict:
        """OpenAI / Groq function calling format"""
        # Clean properties — remove internal 'required' and 'default' keys from schema
        clean_props = {}
        required_fields = []
        for k, v in self.parameters.items():
            prop = {pk: pv for pk, pv in v.items() if pk not in ("required", "default")}
            clean_props[k] = prop
            if v.get("required", False):
                required_fields.append(k)

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": clean_props,
                    "required": required_fields,
                },
            },
        }


# ── Tool implementations ──────────────────────────────────────────────────────

def get_weather(city: str) -> str:
    """Get current weather using wttr.in — completely free, no API key needed"""
    try:
        url = f"https://wttr.in/{urllib.parse.quote(city)}?format=j1"
        req = urllib.request.Request(url, headers={"User-Agent": "curl/7.68.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode())

        current = data["current_condition"][0]
        area = data["nearest_area"][0]
        area_name = area["areaName"][0]["value"]
        country = area["country"][0]["value"]

        return (
            f"Weather in {area_name}, {country}:\n"
            f"  Temperature: {current['temp_C']}°C (feels like {current['FeelsLikeC']}°C)\n"
            f"  Condition: {current['weatherDesc'][0]['value']}\n"
            f"  Humidity: {current['humidity']}%\n"
            f"  Wind: {current['windspeedKmph']} km/h {current['winddir16Point']}\n"
            f"  Visibility: {current['visibility']} km"
        )
    except Exception as e:
        return f"Could not fetch weather for '{city}'. Error: {e}"


def web_search(query: str, max_results: int = 5) -> str:
    """
    Web search using multiple free sources:
    1. DuckDuckGo Instant Answer API
    2. Google News RSS (current news ke liye)
    3. Wikipedia API (factual info ke liye)
    """
    import re

    # --- Try DuckDuckGo Instant Answer ---
    try:
        url = f"https://api.duckduckgo.com/?q={urllib.parse.quote(query)}&format=json&no_html=1&skip_disambig=1&no_redirect=1"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read().decode())

        results = []
        if data.get("AbstractText"):
            results.append(f"Summary: {data['AbstractText']}")
            if data.get("AbstractSource"):
                results.append(f"Source: {data['AbstractSource']}")
        if data.get("Answer"):
            results.append(f"Direct Answer: {data['Answer']}")
        for r in data.get("RelatedTopics", [])[:3]:
            if isinstance(r, dict) and r.get("Text"):
                results.append(f"• {r['Text']}")
        if results:
            return "\n".join(results)
    except Exception:
        pass

    # --- Google News RSS (current/breaking news) ---
    try:
        news_url = f"https://news.google.com/rss/search?q={urllib.parse.quote(query)}&hl=en-US&gl=US&ceid=US:en"
        req = urllib.request.Request(news_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            rss = resp.read().decode("utf-8", errors="ignore")

        # Parse <item> blocks
        items = re.findall(r"<item>(.*?)</item>", rss, re.DOTALL)

        articles = []
        for item in items[:max_results]:
            title_m = re.search(r"<title>(.*?)</title>", item, re.DOTALL)
            date_m  = re.search(r"<pubDate>(.*?)</pubDate>", item, re.DOTALL)
            src_m   = re.search(r"<source[^>]*>(.*?)</source>", item, re.DOTALL)

            title = re.sub(r"<[^>]+>|<!\[CDATA\[|\]\]>", "", title_m.group(1)).strip() if title_m else ""
            date  = date_m.group(1).strip()[:22] if date_m else ""
            source = re.sub(r"<[^>]+>", "", src_m.group(1)).strip() if src_m else ""

            if title and title.lower() not in ("rss", "google news"):
                entry = f"📰 {title}"
                if source: entry += f" — {source}"
                if date:   entry += f"\n   🗓 {date}"
                articles.append(entry)

        if articles:
            return "Latest News:\n\n" + "\n\n".join(articles)
    except Exception:
        pass

    # --- Wikipedia full-text search fallback ---
    try:
        search_url = (
            f"https://en.wikipedia.org/w/api.php?action=query&list=search"
            f"&srsearch={urllib.parse.quote(query)}&format=json&srlimit={max_results}"
        )
        req = urllib.request.Request(search_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read().decode())
        items = data.get("query", {}).get("search", [])
        if items:
            results = []
            for item in items[:max_results]:
                snippet = re.sub(r"<[^>]+>", "", item.get("snippet", ""))
                results.append(f"• {item['title']}: {snippet}")
            return "Wikipedia results:\n" + "\n".join(results)
    except Exception:
        pass

    return f"Search unavailable for: '{query}'. Answering from training knowledge."


def calculator(expression: str) -> str:
    """Safe math calculator"""
    allowed = set("0123456789+-*/().%** ")
    if not all(c in allowed for c in expression):
        return "Error: Invalid characters in expression"
    try:
        result = eval(expression, {"__builtins__": {}})  # noqa: S307
        return f"{expression} = {result}"
    except Exception as e:
        return f"Calculation error: {e}"


def get_datetime(timezone: str = "local") -> str:
    """Current date and time"""
    now = datetime.datetime.now()
    return f"Current datetime: {now.strftime('%Y-%m-%d %H:%M:%S')} ({timezone})"


def read_file(filepath: str) -> str:
    """File content read karo"""
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()
        return f"File: {filepath}\n---\n{content[:3000]}"
    except FileNotFoundError:
        return f"Error: File not found: {filepath}"
    except Exception as e:
        return f"Error reading file: {e}"


def write_file(filepath: str, content: str) -> str:
    """File write karo"""
    try:
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Successfully written {len(content)} chars to {filepath}"
    except Exception as e:
        return f"Error writing file: {e}"


def python_repl(code: str) -> str:
    """Python code execute karo (sandboxed output)"""
    import io
    import contextlib

    output = io.StringIO()
    try:
        with contextlib.redirect_stdout(output):
            exec(code, {"__builtins__": __builtins__})  # noqa: S102
        result = output.getvalue()
        return result if result else "Code executed (no output)"
    except Exception as e:
        return f"Execution error: {type(e).__name__}: {e}"


# ── Tool registry ─────────────────────────────────────────────────────────────

TOOL_REGISTRY = {
    "get_weather": (
        get_weather,
        Tool(
            name="get_weather",
            description="Get current weather for any city. Use this for weather questions.",
            parameters={
                "city": {"type": "string", "description": "City name e.g. 'Delhi', 'Mumbai', 'London'", "required": True},
            },
        ),
    ),
    "web_search": (
        web_search,
        Tool(
            name="web_search",
            description="Search the web for current information, news, facts. Use for any question about real-world events.",
            parameters={
                "query": {"type": "string", "description": "Search query in English"},
            },
        ),
    ),
    "calculator": (
        calculator,
        Tool(
            name="calculator",
            description="Evaluate math expressions. Supports +,-,*,/,**,%",
            parameters={
                "expression": {"type": "string", "description": "Math expression e.g. '2**10 + 100'", "required": True},
            },
        ),
    ),
    "get_datetime": (
        get_datetime,
        Tool(
            name="get_datetime",
            description="Get current date and time",
            parameters={
                "timezone": {"type": "string", "description": "Timezone name", "default": "local"},
            },
        ),
    ),
    "read_file": (
        read_file,
        Tool(
            name="read_file",
            description="Read contents of a file",
            parameters={
                "filepath": {"type": "string", "description": "Path to file", "required": True},
            },
        ),
    ),
    "write_file": (
        write_file,
        Tool(
            name="write_file",
            description="Write content to a file",
            parameters={
                "filepath": {"type": "string", "description": "Path to file", "required": True},
                "content": {"type": "string", "description": "Content to write", "required": True},
            },
        ),
    ),
    "python_repl": (
        python_repl,
        Tool(
            name="python_repl",
            description="Execute Python code and return output",
            parameters={
                "code": {"type": "string", "description": "Python code to execute", "required": True},
            },
        ),
    ),
}


def execute_tool(name: str, **kwargs) -> Any:
    if name not in TOOL_REGISTRY:
        return f"Unknown tool: {name}"
    func, tool = TOOL_REGISTRY[name]
    # Type coerce — integers passed as strings fix karo
    import inspect
    sig = inspect.signature(func)
    for param_name, param in sig.parameters.items():
        if param_name in kwargs and param.annotation == int:
            try:
                kwargs[param_name] = int(kwargs[param_name])
            except (ValueError, TypeError):
                pass
    return func(**kwargs)


def get_tool_schemas() -> list:
    return [tool.to_dict() for _, (_, tool) in TOOL_REGISTRY.items()]
