"""SQLite-backed storage for context, conversations, and tool actions."""

import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from config import DB_PATH


class ContextStore:
    """
    Persistent store used by the bot.

    Public methods intentionally match the old in-memory store so the API layer
    and decision engine do not need to change.
    """

    TABLE_BY_SCOPE = {
        "category": "categories",
        "merchant": "merchants",
        "customer": "customers",
        "trigger": "triggers",
    }

    def __init__(self, db_path: str = DB_PATH):
        self.db_path = Path(db_path)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self):
        cur = self.conn.cursor()
        for table in self.TABLE_BY_SCOPE.values():
            cur.execute(f"""
                CREATE TABLE IF NOT EXISTS {table} (
                    id TEXT PRIMARY KEY,
                    version INTEGER NOT NULL,
                    payload TEXT NOT NULL,
                    stored_at TEXT NOT NULL
                )
            """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                conversation_id TEXT PRIMARY KEY,
                merchant_id TEXT,
                trigger_id TEXT,
                state_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS tool_actions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT,
                merchant_id TEXT,
                tool_name TEXT NOT NULL,
                input_json TEXT NOT NULL,
                result_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS suppression_keys (
                key TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        self.conn.commit()

    def push(self, scope: str, context_id: str, version: int, payload: dict) -> dict:
        """Accept a context push with stale-version protection."""
        table = self.TABLE_BY_SCOPE.get(scope)
        if not table:
            return {"accepted": False, "reason": "invalid_scope"}

        existing = self.conn.execute(f"SELECT version FROM {table} WHERE id = ?", (context_id,)).fetchone()
        if existing and existing["version"] >= version:
            return {
                "accepted": False,
                "reason": "stale_version",
                "current_version": existing["version"],
            }

        stored_at = datetime.utcnow().isoformat() + "Z"
        payload_json = json.dumps(payload, ensure_ascii=False)
        self.conn.execute(
            f"""
            INSERT INTO {table} (id, version, payload, stored_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                version = excluded.version,
                payload = excluded.payload,
                stored_at = excluded.stored_at
            """,
            (context_id, version, payload_json, stored_at),
        )
        self.conn.commit()
        return {
            "accepted": True,
            "ack_id": f"ack_{context_id}_v{version}",
            "stored_at": stored_at,
        }

    def get(self, scope: str, context_id: str) -> dict | None:
        """Get one context payload by scope and id."""
        table = self.TABLE_BY_SCOPE.get(scope)
        if not table:
            return None
        row = self.conn.execute(f"SELECT payload FROM {table} WHERE id = ?", (context_id,)).fetchone()
        return json.loads(row["payload"]) if row else None

    def get_all(self, scope: str) -> list[dict]:
        """Get all payloads for one scope."""
        return [payload for _, payload in self.get_all_with_ids(scope)]

    def get_all_with_ids(self, scope: str) -> list[tuple[str, dict]]:
        """Get all (context_id, payload) pairs for one scope."""
        table = self.TABLE_BY_SCOPE.get(scope)
        if not table:
            return []
        rows = self.conn.execute(f"SELECT id, payload FROM {table}").fetchall()
        return [(row["id"], json.loads(row["payload"])) for row in rows]

    def counts(self) -> dict[str, int]:
        """Return count of stored contexts per scope."""
        result = {}
        for scope, table in self.TABLE_BY_SCOPE.items():
            row = self.conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()
            result[scope] = int(row["n"])
        return result

    def suppress_conversation(self, conversation_id: str):
        self._mark_suppression(conversation_id, "conversation")

    def is_conversation_suppressed(self, conversation_id: str) -> bool:
        return self._has_suppression(conversation_id, "conversation")

    def mark_trigger_fired(self, suppression_key: str):
        if suppression_key:
            self._mark_suppression(suppression_key, "trigger")

    def is_trigger_fired(self, suppression_key: str) -> bool:
        return bool(suppression_key) and self._has_suppression(suppression_key, "trigger")

    def mark_trigger_kind_fired(self, merchant_id: str, trigger_kind: str):
        """Track recent merchant+trigger-kind sends for cooldown decisions."""
        if merchant_id and trigger_kind:
            self._mark_suppression(f"cooldown:{merchant_id}:{trigger_kind}", "cooldown")

    def is_trigger_kind_in_cooldown(self, merchant_id: str, trigger_kind: str, hours: int = 48) -> bool:
        """Return True if this merchant got the same trigger kind recently."""
        key = f"cooldown:{merchant_id}:{trigger_kind}"
        row = self.conn.execute(
            "SELECT created_at FROM suppression_keys WHERE key = ? AND kind = ?",
            (key, "cooldown"),
        ).fetchone()
        if not row:
            return False
        try:
            created = datetime.fromisoformat(row["created_at"].rstrip("Z"))
            return datetime.utcnow() - created < timedelta(hours=hours)
        except ValueError:
            return True

    def _mark_suppression(self, key: str, kind: str):
        now = datetime.utcnow().isoformat() + "Z"
        self.conn.execute(
            """
            INSERT OR IGNORE INTO suppression_keys (key, kind, created_at)
            VALUES (?, ?, ?)
            """,
            (key, kind, now),
        )
        self.conn.commit()

    def _has_suppression(self, key: str, kind: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM suppression_keys WHERE key = ? AND kind = ?",
            (key, kind),
        ).fetchone()
        return row is not None

    def save_conversation(self, conversation_id: str, merchant_id: str, trigger_id: str, state: dict):
        """Persist a conversation state dict."""
        now = datetime.utcnow().isoformat() + "Z"
        self.conn.execute(
            """
            INSERT INTO conversations (conversation_id, merchant_id, trigger_id, state_json, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(conversation_id) DO UPDATE SET
                merchant_id = excluded.merchant_id,
                trigger_id = excluded.trigger_id,
                state_json = excluded.state_json,
                updated_at = excluded.updated_at
            """,
            (conversation_id, merchant_id, trigger_id, json.dumps(state, ensure_ascii=False), now),
        )
        self.conn.commit()

    def get_conversation(self, conversation_id: str) -> dict | None:
        row = self.conn.execute(
            "SELECT state_json FROM conversations WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchone()
        return json.loads(row["state_json"]) if row else None

    def record_tool_action(
        self,
        conversation_id: str,
        merchant_id: str,
        tool_name: str,
        tool_input: dict,
        result: dict,
    ) -> dict:
        """Store a mock tool execution result."""
        now = datetime.utcnow().isoformat() + "Z"
        cur = self.conn.execute(
            """
            INSERT INTO tool_actions
                (conversation_id, merchant_id, tool_name, input_json, result_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                conversation_id,
                merchant_id,
                tool_name,
                json.dumps(tool_input, ensure_ascii=False),
                json.dumps(result, ensure_ascii=False),
                now,
            ),
        )
        self.conn.commit()
        return {"tool_action_id": cur.lastrowid, "created_at": now}

    def get_recent_tool_actions(self, merchant_id: str, limit: int = 3) -> list[dict]:
        """Return recent tool action records for one merchant."""
        rows = self.conn.execute(
            """
            SELECT tool_name, input_json, result_json, created_at
            FROM tool_actions
            WHERE merchant_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (merchant_id, limit),
        ).fetchall()
        return [
            {
                "tool_name": row["tool_name"],
                "input": json.loads(row["input_json"]),
                "result": json.loads(row["result_json"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def get_recent_conversations_for_merchant(self, merchant_id: str, limit: int = 3) -> list[dict]:
        """Return recent conversation state summaries for one merchant."""
        rows = self.conn.execute(
            """
            SELECT conversation_id, trigger_id, state_json, updated_at
            FROM conversations
            WHERE merchant_id = ?
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            (merchant_id, limit),
        ).fetchall()
        result = []
        for row in rows:
            state = json.loads(row["state_json"])
            turns = state.get("turns", [])
            result.append({
                "conversation_id": row["conversation_id"],
                "trigger_id": row["trigger_id"],
                "updated_at": row["updated_at"],
                "last_turn": turns[-1] if turns else None,
                "turn_count": len(turns),
                "last_tool_result": state.get("last_tool_result"),
            })
        return result

    def get_category_for_merchant(self, merchant_id: str) -> dict | None:
        merchant = self.get("merchant", merchant_id)
        if not merchant:
            return None
        return self.get("category", merchant.get("category_slug", ""))

    def get_customer_for_trigger(self, trigger: dict) -> dict | None:
        customer_id = trigger.get("customer_id")
        return self.get("customer", customer_id) if customer_id else None

    def get_merchant_for_trigger(self, trigger: dict) -> dict | None:
        merchant_id = trigger.get("merchant_id")
        return self.get("merchant", merchant_id) if merchant_id else None
