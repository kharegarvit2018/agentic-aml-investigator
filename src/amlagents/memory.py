"""Three memory types.

- ShortTermMemory: the working context of one agent run, with compaction (older observations are
  replaced by compact digests once a token limit is hit). This is the biggest token saver.
- EpisodicMemory: past case outcomes, retrieved as precedent for similar new cases (SQLite).
- SemanticMemory: durable facts about entities (e.g. "C003 property sale documented"), vector-searchable.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

from .llm import estimate_tokens
from .rag import HashingEmbedder


class ShortTermMemory:
    def __init__(self, limit_tokens: int | None = 1200, keep_recent: int = 2) -> None:
        self.messages: list[dict[str, Any]] = []
        self.limit, self.keep_recent = limit_tokens, keep_recent
        self.compactions = 0

    def add(self, message: dict[str, Any]) -> None:
        self.messages.append(message)
        self._compact()

    def tokens(self) -> int:
        return estimate_tokens(json.dumps(self.messages))

    def _compact(self) -> None:
        if self.limit is None or self.tokens() <= self.limit:
            return
        tool_idx = [i for i, m in enumerate(self.messages) if m["role"] == "tool" and not m.get("compacted")]
        for i in tool_idx[: max(len(tool_idx) - self.keep_recent, 0)]:
            m = self.messages[i]
            try:
                data = json.loads(m["content"])
                small = {k: v for k, v in data.items() if len(json.dumps(v, default=str)) < 120} if isinstance(data, dict) else {}
                digest = {"digest": True, **dict(list(small.items())[:12]),
                          "dropped": [k for k in (data if isinstance(data, dict) else {}) if k not in small]}
            except (json.JSONDecodeError, TypeError):
                digest = {"digest": True, "text": m["content"][:160]}
            self.messages[i] = {**m, "content": json.dumps(digest), "compacted": True}
            self.compactions += 1
            if self.tokens() <= self.limit:
                break


class _Store:
    def __init__(self, path: str | Path, table: str) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.table = table
        self.conn.execute(f"CREATE TABLE IF NOT EXISTS {table} (key TEXT PRIMARY KEY, text TEXT, meta TEXT, vec TEXT)")
        self.embedder = HashingEmbedder(256)

    def upsert(self, key: str, text: str, meta: dict[str, Any]) -> None:
        with self.conn:
            self.conn.execute(f"INSERT OR REPLACE INTO {self.table} VALUES (?,?,?,?)",
                              (key, text, json.dumps(meta), json.dumps(self.embedder.embed(text))))

    def search(self, query: str, k: int = 3, where: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        qv = self.embedder.embed(query)
        scored = []
        for key, text, meta, vec in self.conn.execute(f"SELECT key, text, meta, vec FROM {self.table}"):
            m = json.loads(meta)
            if any(m.get(a) != b for a, b in (where or {}).items()):
                continue
            score = sum(a * b for a, b in zip(qv, json.loads(vec)))
            scored.append({"key": key, "text": text, "meta": m, "score": round(score, 3)})
        return sorted(scored, key=lambda r: -r["score"])[:k]


class EpisodicMemory(_Store):
    def __init__(self, path: str | Path = ":memory:") -> None:
        super().__init__(path, "episodes")

    def record(self, alert_id: str, summary: str, disposition: str, typologies: list[str]) -> None:
        self.upsert(alert_id, summary, {"disposition": disposition, "typologies": typologies})


class SemanticMemory(_Store):
    def __init__(self, path: str | Path = ":memory:") -> None:
        super().__init__(path, "facts")

    def remember(self, entity: str, fact: str) -> None:
        self.upsert(f"{entity}:{hashlib.sha1(fact.encode()).hexdigest()[:12]}", fact, {"entity": entity})
