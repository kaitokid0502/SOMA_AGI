"""Layer 4 Memory: Tiered embedder, bounded episodic SQLite/vector store, and KuzuDB graph hippocampus."""

from __future__ import annotations

import hashlib
import math
import os
import sqlite3
import time
from collections import deque
from contextlib import closing
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np


class TieredEmbedder:
    """Provides dense text embeddings via sentence-transformers or zero-dependency hashing fallback."""

    def __init__(self, model_name: str, target_dim: int, cache_dir: Optional[str] = None):
        self.model_name = model_name
        self.target_dim = target_dim
        self._st_model = None

        if model_name != "hashing":
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore

                self._st_model = SentenceTransformer(model_name, device="cpu", cache_folder=cache_dir)
                get_dim = getattr(self._st_model, "get_embedding_dimension", None) or self._st_model.get_sentence_embedding_dimension
                self.target_dim = int(get_dim())
            except Exception:
                self._st_model = None

    def encode(self, text: str) -> np.ndarray:
        if self._st_model is not None:
            vec = self._st_model.encode(text, convert_to_numpy=True)
            return np.asarray(vec, dtype=np.float32)

        vec = np.zeros(self.target_dim, dtype=np.float32)
        for token in text.lower().split():
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.target_dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-8 else vec


class BoundedMemoryStore:
    """SQLite interaction log paired with a bounded, time-decayed vector buffer."""

    def __init__(self, work_dir: str, max_items: int = 1000):
        self.db_path = os.path.join(work_dir, "edge_memory.db")
        self.max_items = max_items
        self.vectors: Deque[Tuple[float, str, np.ndarray]] = deque(maxlen=max_items)
        self._init_db()

    def _init_db(self) -> None:
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS interactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    user_text TEXT NOT NULL,
                    action TEXT NOT NULL,
                    response_text TEXT NOT NULL,
                    reward REAL DEFAULT 0.0
                )
                """
            )
            conn.commit()

    def log_interaction(self, user_text: str, action: str, response_text: str, embedding: np.ndarray, reward: float = 0.0) -> None:
        now = time.time()
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.execute(
                "INSERT INTO interactions (ts, user_text, action, response_text, reward) VALUES (?, ?, ?, ?, ?)",
                (now, user_text, action, response_text, reward),
            )
            conn.commit()
        summary = f"Q: {user_text[:120]} -> [{action}] {response_text[:160]}"
        self.vectors.append((now, summary, embedding.astype(np.float32)))

    def search(self, query_embedding: np.ndarray, top_k: int = 3, decay_lambda: float = 1e-5) -> List[str]:
        if not self.vectors:
            return []
        q_norm = float(np.linalg.norm(query_embedding))
        if q_norm < 1e-8:
            return []

        now = time.time()
        scored: List[Tuple[float, str]] = []
        for ts, text, vec in self.vectors:
            v_norm = float(np.linalg.norm(vec))
            if v_norm < 1e-8 or vec.shape != query_embedding.shape:
                continue
            cos = float(np.dot(query_embedding, vec) / (q_norm * v_norm))
            time_weight = 0.3 + 0.7 * math.exp(-decay_lambda * max(0.0, now - ts))
            scored.append((cos * time_weight, text))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [text for _, text in scored[:top_k]]


class GraphHippocampus:
    """Knowledge triple store backed by KuzuDB (ARM64/x86_64) with SQLite fallback."""

    def __init__(self, work_dir: str):
        self.kuzu_dir = os.path.join(work_dir, "kuzu_db")
        self.fallback_db = os.path.join(work_dir, "triples_fallback.db")
        self._conn = None

        try:
            import kuzu  # type: ignore

            db = kuzu.Database(self.kuzu_dir)
            self._conn = kuzu.Connection(db)
            self._conn.execute("CREATE NODE TABLE IF NOT EXISTS Entity(name STRING, PRIMARY KEY(name))")
            self._conn.execute("CREATE REL TABLE IF NOT EXISTS Rel(FROM Entity TO Entity, pred STRING)")
        except Exception:
            self._conn = None
            with closing(sqlite3.connect(self.fallback_db)) as conn:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS triples (subj TEXT, pred TEXT, obj TEXT, PRIMARY KEY(subj, pred, obj))"
                )
                conn.commit()

    def memorize(self, subj: str, pred: str, obj: str) -> None:
        subj, pred, obj = subj.strip()[:80], pred.strip()[:40], obj.strip()[:80]
        if not (subj and pred and obj):
            return

        if self._conn is not None:
            try:
                self._conn.execute("MERGE (:Entity {name: $s})", {"s": subj})
                self._conn.execute("MERGE (:Entity {name: $o})", {"o": obj})
                self._conn.execute(
                    "MATCH (a:Entity {name: $s}), (b:Entity {name: $o}) MERGE (a)-[:Rel {pred: $p}]->(b)",
                    {"s": subj, "o": obj, "p": pred},
                )
                return
            except Exception:
                pass

        with closing(sqlite3.connect(self.fallback_db)) as conn:
            conn.execute("INSERT OR IGNORE INTO triples (subj, pred, obj) VALUES (?, ?, ?)", (subj, pred, obj))
            conn.commit()

    def recall(self, query: str, limit: int = 3) -> List[str]:
        tokens = [t.strip(".,?!").lower() for t in query.split() if len(t) > 2]
        if not tokens:
            return []

        results: List[str] = []
        if self._conn is not None:
            try:
                res = self._conn.execute("MATCH (a:Entity)-[r:Rel]->(b:Entity) RETURN a.name, r.pred, b.name LIMIT 100")
                while res.has_next():
                    s, p, o = res.get_next()
                    if any(tok in s.lower() or tok in o.lower() for tok in tokens):
                        results.append(f"({s}) -[{p}]-> ({o})")
                        if len(results) >= limit:
                            break
                return results
            except Exception:
                pass

        with closing(sqlite3.connect(self.fallback_db)) as conn:
            rows = conn.execute("SELECT subj, pred, obj FROM triples").fetchall()
        for s, p, o in rows:
            if any(tok in s.lower() or tok in o.lower() for tok in tokens):
                results.append(f"({s}) -[{p}]-> ({o})")
                if len(results) >= limit:
                    break
        return results
