"""A minimal durable state-graph engine (the core idea behind LangGraph / ADK workflows).

Nodes are pure functions `state -> updates`. Edges can be conditional. The state is checkpointed to
SQLite after every node, so a run can stop at an interrupt (human-in-the-loop), survive a crash, and be
resumed later by thread id.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable

END = "__end__"
Node = Callable[[dict[str, Any]], dict[str, Any]]


class Checkpointer:
    def __init__(self, path: str | Path = ":memory:") -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.execute("""CREATE TABLE IF NOT EXISTS checkpoints (thread_id TEXT, seq INTEGER, next_node TEXT,
                             status TEXT, state TEXT, ts REAL, PRIMARY KEY (thread_id, seq))""")

    def save(self, thread_id: str, next_node: str, status: str, state: dict[str, Any]) -> None:
        with self.conn:
            seq = self.conn.execute("SELECT COALESCE(MAX(seq), 0) + 1 FROM checkpoints WHERE thread_id=?", (thread_id,)).fetchone()[0]
            self.conn.execute("INSERT INTO checkpoints VALUES (?,?,?,?,?,?)",
                              (thread_id, seq, next_node, status, json.dumps(state, default=str), time.time()))

    def latest(self, thread_id: str) -> tuple[str, str, dict[str, Any]] | None:
        row = self.conn.execute("SELECT next_node, status, state FROM checkpoints WHERE thread_id=? ORDER BY seq DESC LIMIT 1",
                                (thread_id,)).fetchone()
        return (row[0], row[1], json.loads(row[2])) if row else None

    def interrupted(self) -> list[tuple[str, str, dict[str, Any]]]:
        rows = self.conn.execute("""SELECT c.thread_id, c.next_node, c.state FROM checkpoints c
                                    JOIN (SELECT thread_id, MAX(seq) s FROM checkpoints GROUP BY thread_id) m
                                    ON m.thread_id = c.thread_id AND m.s = c.seq WHERE c.status = 'interrupted'""").fetchall()
        return [(t, n, json.loads(s)) for t, n, s in rows]

    def history(self, thread_id: str) -> list[dict[str, Any]]:
        return [{"seq": s, "next": n, "status": st} for s, n, st in
                self.conn.execute("SELECT seq, next_node, status FROM checkpoints WHERE thread_id=? ORDER BY seq", (thread_id,))]


class Graph:
    def __init__(self) -> None:
        self.nodes: dict[str, Node] = {}
        self.edges: dict[str, str] = {}
        self.routers: dict[str, Callable[[dict[str, Any]], str]] = {}
        self.entry = ""
        self.interrupt_before: set[str] = set()

    def add_node(self, name: str, fn: Node) -> "Graph":
        self.nodes[name] = fn
        return self

    def add_edge(self, src: str, dst: str) -> "Graph":
        self.edges[src] = dst
        return self

    def add_router(self, src: str, fn: Callable[[dict[str, Any]], str]) -> "Graph":
        self.routers[src] = fn
        return self

    def next_of(self, node: str, state: dict[str, Any]) -> str:
        if node in self.routers:
            return self.routers[node](state)
        return self.edges.get(node, END)

    def compile(self, checkpointer: Checkpointer, interrupt_before: set[str] | None = None) -> "Runner":
        self.interrupt_before = set(interrupt_before or ())
        return Runner(self, checkpointer)


class Runner:
    def __init__(self, graph: Graph, checkpointer: Checkpointer, max_steps: int = 50) -> None:
        self.graph, self.cp, self.max_steps = graph, checkpointer, max_steps

    def invoke(self, state: dict[str, Any], thread_id: str) -> dict[str, Any]:
        return self._run(self.graph.entry, state, thread_id, skip_interrupt=False)

    def resume(self, thread_id: str, updates: dict[str, Any]) -> dict[str, Any]:
        saved = self.cp.latest(thread_id)
        if not saved or saved[1] != "interrupted":
            raise ValueError(f"thread {thread_id} is not waiting for input")
        node, _, state = saved
        return self._run(node, {**state, **updates}, thread_id, skip_interrupt=True)

    def _run(self, node: str, state: dict[str, Any], thread_id: str, skip_interrupt: bool) -> dict[str, Any]:
        for _ in range(self.max_steps):
            if node == END:
                self.cp.save(thread_id, END, "done", state)
                return {**state, "_status": "done"}
            if node in self.graph.interrupt_before and not skip_interrupt:
                self.cp.save(thread_id, node, "interrupted", state)
                return {**state, "_status": "interrupted", "_waiting_at": node}
            skip_interrupt = False
            state = {**state, **self.graph.nodes[node](state)}
            node = self.graph.next_of(node, state)
            self.cp.save(thread_id, node, "running", state)
        raise RuntimeError("graph exceeded max steps (possible loop)")
