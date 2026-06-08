"""
Agent memory systems:
- ShortTermMemory: Conversation window (in-context)
- VectorMemory: Long-term semantic search (ChromaDB — free local)
"""

import json
import uuid
from typing import Optional
from collections import deque
from datetime import datetime


class ShortTermMemory:
    """
    Sliding window conversation history.
    Stores raw dicts — fully JSON serializable for any API.
    """

    def __init__(self, max_messages: int = 20, system_prompt: str = None):
        self.messages: deque = deque(maxlen=max_messages)
        self.system_prompt = system_prompt or (
            "You are a helpful AI assistant with access to tools. "
            "Think step by step. Use tools when needed. "
            "Be concise and accurate."
        )

    def add(self, role: str, content: str):
        self.messages.append({"role": role, "content": content})

    def add_raw(self, msg: dict):
        """Add a pre-built dict directly — for tool_calls / tool results"""
        self.messages.append(msg)

    def get_messages(self) -> list:
        msgs = [{"role": "system", "content": self.system_prompt}]
        msgs.extend(self.messages)
        return msgs

    def clear(self):
        self.messages.clear()

    def __len__(self):
        return len(self.messages)


class VectorMemory:
    """
    Long-term memory using ChromaDB (free, runs locally).
    Semantic search — similar memories dhundho.
    
    pip install chromadb
    """

    def __init__(self, collection_name: str = "agent_memory",
                 persist_dir: str = "data/vector_memory"):
        try:
            import chromadb
            self.client = chromadb.PersistentClient(path=persist_dir)
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            self.available = True
            print(f"VectorMemory initialized | collection: {collection_name}")
        except ImportError:
            print("Warning: chromadb not installed. VectorMemory disabled.")
            print("Install: pip install chromadb")
            self.available = False

    def store(self, text: str, metadata: dict = None) -> str:
        if not self.available:
            return ""
        doc_id = str(uuid.uuid4())
        self.collection.add(
            documents=[text],
            metadatas=[metadata or {}],
            ids=[doc_id],
        )
        return doc_id

    def search(self, query: str, n_results: int = 3) -> list[str]:
        if not self.available or self.collection.count() == 0:
            return []
        results = self.collection.query(
            query_texts=[query],
            n_results=min(n_results, self.collection.count()),
        )
        return results["documents"][0] if results["documents"] else []

    def store_conversation(self, user_msg: str, assistant_msg: str):
        self.store(
            text=f"User: {user_msg}\nAssistant: {assistant_msg}",
            metadata={"type": "conversation", "timestamp": datetime.now().isoformat()},
        )
