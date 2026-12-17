"""SQLite BlackboardStore implementation backed by aiosqlite in WAL mode."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from pydantic_ai_state_search.errors import (
    BlackboardConflictError,
    SearchAlreadyExistsError,
    SearchNotFoundError,
)
from pydantic_ai_state_search.models import (
    BlackboardSnapshot,
    Confidence,
    Fact,
    FactInput,
    Hint,
    HintAuthor,
    HintInput,
    Intent,
    IntentInput,
    IntentStatus,
    SearchMetadata,
    SearchStatus,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS searches (
    search_id TEXT PRIMARY KEY,
    goal TEXT NOT NULL,
    constraints_json TEXT NOT NULL,
    status TEXT NOT NULL,
    final_answer TEXT,
    step_count INTEGER NOT NULL DEFAULT 0,
    revision INTEGER NOT NULL DEFAULT 1,
    next_fact_seq INTEGER NOT NULL DEFAULT 1,
    next_intent_seq INTEGER NOT NULL DEFAULT 1,
    next_hint_seq INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS facts (
    search_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    id TEXT NOT NULL,
    statement TEXT NOT NULL,
    evidence TEXT NOT NULL,
    confidence TEXT NOT NULL,
    source_intent_id TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (search_id, id),
    FOREIGN KEY (search_id) REFERENCES searches(search_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS intents (
    search_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    id TEXT NOT NULL,
    goal TEXT NOT NULL,
    source_fact_ids_json TEXT NOT NULL,
    priority INTEGER NOT NULL,
    status TEXT NOT NULL,
    drop_reason TEXT,
    claimed_by TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (search_id, id),
    FOREIGN KEY (search_id) REFERENCES searches(search_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS hints (
    search_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    id TEXT NOT NULL,
    text TEXT NOT NULL,
    author TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (search_id, id),
    FOREIGN KEY (search_id) REFERENCES searches(search_id) ON DELETE CASCADE
);
"""


def _import_aiosqlite() -> Any:
    try:
        import aiosqlite
    except ImportError as exc:
        raise ImportError(
            'aiosqlite is required for SqliteBlackboardStore. '
            'Install it with `uv add "pydantic-ai-state-search[sqlite]"`.'
        ) from exc
    return aiosqlite


class SqliteBlackboardStore:
    """SQLite-backed BlackboardStore using aiosqlite in WAL mode."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        self._init_lock = asyncio.Lock()
        self._initialized = False

    async def _connect(self) -> Any:
        aiosqlite = _import_aiosqlite()
        conn = await aiosqlite.connect(self.db_path, isolation_level=None)
        conn.row_factory = aiosqlite.Row
        await conn.execute('PRAGMA journal_mode=WAL')
        await conn.execute('PRAGMA foreign_keys=ON')
        await conn.execute('PRAGMA busy_timeout=5000')
        if not self._initialized:
            async with self._init_lock:
                if not self._initialized:
                    await conn.executescript(_SCHEMA_SQL)
                    self._initialized = True
        return conn

    async def create_search(
        self,
        search_id: str,
        goal: str,
        constraints: Sequence[str] = (),
        initial_facts: Sequence[FactInput] = (),
        initial_intents: Sequence[IntentInput] = (),
    ) -> BlackboardSnapshot:
        now = datetime.now(UTC)
        now_iso = now.isoformat()
        conn = await self._connect()
        try:
            await conn.execute('BEGIN IMMEDIATE')
            try:
                cursor = await conn.execute(
                    'SELECT 1 FROM searches WHERE search_id = ?',
                    (search_id,),
                )
                if await cursor.fetchone() is not None:
                    raise SearchAlreadyExistsError(search_id)

                fact_seq = 1 + len(initial_facts)
                intent_seq = 1 + len(initial_intents)
                await conn.execute(
                    """
                    INSERT INTO searches (
                        search_id, goal, constraints_json, status, final_answer,
                        step_count, revision, next_fact_seq, next_intent_seq, next_hint_seq,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        search_id,
                        goal,
                        json.dumps(list(constraints)),
                        'running',
                        None,
                        0,
                        1,
                        fact_seq,
                        intent_seq,
                        1,
                        now_iso,
                        now_iso,
                    ),
                )

                for idx, fact_in in enumerate(initial_facts, start=1):
                    await conn.execute(
                        """
                        INSERT INTO facts (
                            search_id, seq, id, statement, evidence,
                            confidence, source_intent_id, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            search_id,
                            idx,
                            f'F{idx}',
                            fact_in.statement,
                            fact_in.evidence,
                            fact_in.confidence,
                            fact_in.source_intent_id,
                            now_iso,
                        ),
                    )

                for idx, intent_in in enumerate(initial_intents, start=1):
                    await conn.execute(
                        """
                        INSERT INTO intents (
                            search_id, seq, id, goal, source_fact_ids_json,
                            priority, status, drop_reason, claimed_by, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            search_id,
                            idx,
                            f'I{idx}',
                            intent_in.goal,
                            json.dumps(list(intent_in.source_fact_ids)),
                            intent_in.priority,
                            'open',
                            None,
                            None,
                            now_iso,
                        ),
                    )

                snapshot = await self._read_snapshot_unlocked(conn, search_id)
                await conn.execute('COMMIT')
                return snapshot
            except BaseException:
                await conn.execute('ROLLBACK')
                raise
        finally:
            await conn.close()

    async def get_snapshot(self, search_id: str) -> BlackboardSnapshot:
        conn = await self._connect()
        try:
            return await self._read_snapshot_unlocked(conn, search_id)
        finally:
            await conn.close()

    async def list_searches(self) -> list[SearchMetadata]:
        conn = await self._connect()
        try:
            cursor = await conn.execute(
                """
                SELECT search_id, goal, constraints_json, status, final_answer,
                       step_count, created_at, updated_at
                FROM searches
                ORDER BY created_at ASC
                """
            )
            rows = await cursor.fetchall()
            return [
                SearchMetadata(
                    search_id=row['search_id'],
                    goal=row['goal'],
                    constraints=json.loads(row['constraints_json']),
                    status=cast(SearchStatus, row['status']),
                    final_answer=row['final_answer'],
                    step_count=row['step_count'],
                    created_at=datetime.fromisoformat(row['created_at']),
                    updated_at=datetime.fromisoformat(row['updated_at']),
                )
                for row in rows
            ]
        finally:
            await conn.close()

    async def commit(
        self,
        search_id: str,
        *,
        expected_revision: int,
        new_facts: Sequence[FactInput] = (),
        new_intents: Sequence[IntentInput] = (),
        updated_intents: Sequence[Intent] = (),
        new_hints: Sequence[HintInput] = (),
        status: SearchStatus | None = None,
        final_answer: str | None = None,
        increment_step: bool = False,
    ) -> BlackboardSnapshot:
        now = datetime.now(UTC)
        now_iso = now.isoformat()
        conn = await self._connect()
        try:
            await conn.execute('BEGIN IMMEDIATE')
            try:
                cursor = await conn.execute(
                    """
                    SELECT revision, status, final_answer, step_count,
                           next_fact_seq, next_intent_seq, next_hint_seq
                    FROM searches
                    WHERE search_id = ?
                    """,
                    (search_id,),
                )
                row = await cursor.fetchone()
                if row is None:
                    raise SearchNotFoundError(search_id)

                actual_revision = int(row['revision'])
                if actual_revision != expected_revision:
                    raise BlackboardConflictError(search_id, expected_revision, actual_revision)

                next_fact_seq = int(row['next_fact_seq'])
                next_intent_seq = int(row['next_intent_seq'])
                next_hint_seq = int(row['next_hint_seq'])

                for fact_in in new_facts:
                    await conn.execute(
                        """
                        INSERT INTO facts (
                            search_id, seq, id, statement, evidence,
                            confidence, source_intent_id, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            search_id,
                            next_fact_seq,
                            f'F{next_fact_seq}',
                            fact_in.statement,
                            fact_in.evidence,
                            fact_in.confidence,
                            fact_in.source_intent_id,
                            now_iso,
                        ),
                    )
                    next_fact_seq += 1

                for intent in updated_intents:
                    await conn.execute(
                        """
                        UPDATE intents
                        SET goal = ?, source_fact_ids_json = ?, priority = ?,
                            status = ?, drop_reason = ?, claimed_by = ?
                        WHERE search_id = ? AND id = ?
                        """,
                        (
                            intent.goal,
                            json.dumps(list(intent.source_fact_ids)),
                            intent.priority,
                            intent.status,
                            intent.drop_reason,
                            intent.claimed_by,
                            search_id,
                            intent.id,
                        ),
                    )

                for intent_in in new_intents:
                    await conn.execute(
                        """
                        INSERT INTO intents (
                            search_id, seq, id, goal, source_fact_ids_json,
                            priority, status, drop_reason, claimed_by, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            search_id,
                            next_intent_seq,
                            f'I{next_intent_seq}',
                            intent_in.goal,
                            json.dumps(list(intent_in.source_fact_ids)),
                            intent_in.priority,
                            'open',
                            None,
                            None,
                            now_iso,
                        ),
                    )
                    next_intent_seq += 1

                for hint_in in new_hints:
                    await conn.execute(
                        """
                        INSERT INTO hints (search_id, seq, id, text, author, created_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            search_id,
                            next_hint_seq,
                            f'H{next_hint_seq}',
                            hint_in.text,
                            hint_in.author,
                            now_iso,
                        ),
                    )
                    next_hint_seq += 1

                new_status = status if status is not None else row['status']
                new_answer = final_answer if final_answer is not None else row['final_answer']
                new_step_count = int(row['step_count']) + (1 if increment_step else 0)

                update_cursor = await conn.execute(
                    """
                    UPDATE searches
                    SET revision = revision + 1,
                        status = ?,
                        final_answer = ?,
                        step_count = ?,
                        next_fact_seq = ?,
                        next_intent_seq = ?,
                        next_hint_seq = ?,
                        updated_at = ?
                    WHERE search_id = ? AND revision = ?
                    """,
                    (
                        new_status,
                        new_answer,
                        new_step_count,
                        next_fact_seq,
                        next_intent_seq,
                        next_hint_seq,
                        now_iso,
                        search_id,
                        expected_revision,
                    ),
                )
                if update_cursor.rowcount != 1:  # pragma: no cover
                    raise BlackboardConflictError(search_id, expected_revision, actual_revision)

                snapshot = await self._read_snapshot_unlocked(conn, search_id)
                await conn.execute('COMMIT')
                return snapshot
            except BaseException:
                await conn.execute('ROLLBACK')
                raise
        finally:
            await conn.close()

    async def _read_snapshot_unlocked(self, conn: Any, search_id: str) -> BlackboardSnapshot:
        cursor = await conn.execute(
            """
            SELECT search_id, goal, constraints_json, status, final_answer,
                   step_count, revision, created_at, updated_at
            FROM searches
            WHERE search_id = ?
            """,
            (search_id,),
        )
        row = await cursor.fetchone()
        if row is None:
            raise SearchNotFoundError(search_id)

        metadata = SearchMetadata(
            search_id=row['search_id'],
            goal=row['goal'],
            constraints=json.loads(row['constraints_json']),
            status=cast(SearchStatus, row['status']),
            final_answer=row['final_answer'],
            step_count=int(row['step_count']),
            created_at=datetime.fromisoformat(row['created_at']),
            updated_at=datetime.fromisoformat(row['updated_at']),
        )

        fact_rows = await (
            await conn.execute(
                """
                SELECT id, statement, evidence, confidence, source_intent_id, created_at
                FROM facts
                WHERE search_id = ?
                ORDER BY seq ASC
                """,
                (search_id,),
            )
        ).fetchall()
        facts = [
            Fact(
                id=r['id'],
                statement=r['statement'],
                evidence=r['evidence'],
                confidence=cast(Confidence, r['confidence']),
                source_intent_id=r['source_intent_id'],
                created_at=datetime.fromisoformat(r['created_at']),
            )
            for r in fact_rows
        ]

        intent_rows = await (
            await conn.execute(
                """
                SELECT id, goal, source_fact_ids_json, priority, status,
                       drop_reason, claimed_by, created_at
                FROM intents
                WHERE search_id = ?
                ORDER BY seq ASC
                """,
                (search_id,),
            )
        ).fetchall()
        intents = [
            Intent(
                id=r['id'],
                goal=r['goal'],
                source_fact_ids=json.loads(r['source_fact_ids_json']),
                priority=int(r['priority']),
                status=cast(IntentStatus, r['status']),
                drop_reason=r['drop_reason'],
                claimed_by=r['claimed_by'],
                created_at=datetime.fromisoformat(r['created_at']),
            )
            for r in intent_rows
        ]

        hint_rows = await (
            await conn.execute(
                """
                SELECT id, text, author, created_at
                FROM hints
                WHERE search_id = ?
                ORDER BY seq ASC
                """,
                (search_id,),
            )
        ).fetchall()
        hints = [
            Hint(
                id=r['id'],
                text=r['text'],
                author=cast(HintAuthor, r['author']),
                created_at=datetime.fromisoformat(r['created_at']),
            )
            for r in hint_rows
        ]

        return BlackboardSnapshot(
            metadata=metadata,
            revision=int(row['revision']),
            facts=facts,
            intents=intents,
            hints=hints,
        )
