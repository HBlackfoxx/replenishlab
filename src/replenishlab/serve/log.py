"""The decision log: every recommendation, and what the planner did (FR-SRV-03, FR-SRV-04).

One row per recommendation, with the state it was made in. It is completed
when the planner's order is known, and later with what happened next (when
the order arrived, what was sold, how often the shelf was empty). The log
holds no user identity: who decided is never stored.

It is a SQLite file, so it needs no server and survives a restart. Exported,
it is a table of states, actions and outcomes: the raw material of learning
from logged decisions (offline reinforcement learning).
"""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
import threading
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from replenishlab.serve.recommender import ItemState, Recommendation

_SCHEMA = """
CREATE TABLE IF NOT EXISTS recommendations (
    recommendation_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    item_id TEXT NOT NULL,
    location_id TEXT NOT NULL,
    as_of TEXT NOT NULL,
    state TEXT NOT NULL,
    on_hand REAL NOT NULL,
    backlog REAL NOT NULL,
    on_order REAL NOT NULL,
    erp_suggested_qty REAL,
    learned_qty REAL,
    reference_qty REAL,
    recommended_qty REAL,
    source TEXT NOT NULL,
    flags TEXT NOT NULL,
    explanation TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    outcome TEXT
);
CREATE INDEX IF NOT EXISTS recommendations_item
    ON recommendations (item_id, location_id, created_at);
CREATE TABLE IF NOT EXISTS decisions (
    decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
    recommendation_id TEXT REFERENCES recommendations (recommendation_id),
    item_id TEXT NOT NULL,
    location_id TEXT NOT NULL,
    quantity REAL NOT NULL,
    decided_at TEXT NOT NULL,
    order_reference TEXT
);
CREATE INDEX IF NOT EXISTS decisions_recommendation ON decisions (recommendation_id);
"""

LINK_WINDOW_DAYS = 14
"""A decision without a recommendation id is linked to the item's latest
recommendation made at most this many days before it."""


def _now() -> dt.datetime:
    return dt.datetime.now(tz=dt.UTC)


def _text(moment: dt.datetime) -> str:
    aware = moment if moment.tzinfo is not None else moment.replace(tzinfo=dt.UTC)
    return aware.astimezone(dt.UTC).isoformat(timespec="seconds")


class DecisionLog:
    """A decision log in a SQLite file (or in memory, with no path)."""

    def __init__(self, path: Path | None = None) -> None:
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
        # One connection used from the server's worker threads, one statement at a time.
        self._connection = sqlite3.connect(
            ":memory:" if path is None else str(path), check_same_thread=False
        )
        self._lock = threading.Lock()
        with self._lock, self._connection:
            self._connection.executescript(_SCHEMA)

    def close(self) -> None:
        self._connection.close()

    def record(
        self,
        states: Sequence[ItemState],
        recommendations: Sequence[Recommendation],
        *,
        at: dt.datetime | None = None,
    ) -> None:
        """Write recommendations with the states they answer."""
        created = _text(at or _now())
        rows = [
            (
                made.recommendation_id,
                created,
                state.item_id,
                state.location_id,
                state.as_of.isoformat(),
                state.model_dump_json(),
                state.on_hand,
                state.backlog,
                sum(order.quantity for order in state.open_orders),
                state.erp_suggested_qty,
                made.learned_qty,
                made.reference_qty,
                made.recommended_qty,
                made.source,
                json.dumps(made.flags),
                made.explanation,
                made.policy_version,
            )
            for state, made in zip(states, recommendations, strict=True)
        ]
        with self._lock, self._connection:
            self._connection.executemany(
                "INSERT INTO recommendations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,NULL)", rows
            )

    def decide(
        self,
        *,
        item_id: str,
        location_id: str,
        quantity: float,
        recommendation_id: str | None = None,
        decided_at: dt.datetime | None = None,
        order_reference: str | None = None,
    ) -> str | None:
        """Record what the planner ordered; returns the recommendation it is linked to.

        With no ``recommendation_id``, or one the log does not know, the
        decision is linked to the item's latest recommendation of the last
        ``LINK_WINDOW_DAYS`` days, or to none.
        """
        moment = decided_at or _now()
        decided = _text(moment)
        with self._lock, self._connection:
            linked = None
            if recommendation_id is not None:
                found = self._connection.execute(
                    "SELECT recommendation_id FROM recommendations WHERE recommendation_id = ?",
                    (recommendation_id,),
                ).fetchone()
                linked = None if found is None else str(found[0])
            if linked is None:
                earliest = _text(moment - dt.timedelta(days=LINK_WINDOW_DAYS))
                found = self._connection.execute(
                    "SELECT recommendation_id FROM recommendations "
                    "WHERE item_id = ? AND location_id = ? AND created_at <= ? AND created_at >= ? "
                    "ORDER BY created_at DESC, rowid DESC LIMIT 1",
                    (item_id, location_id, decided, earliest),
                ).fetchone()
                linked = None if found is None else str(found[0])
            self._connection.execute(
                "INSERT INTO decisions (recommendation_id, item_id, location_id, quantity, "
                "decided_at, order_reference) VALUES (?,?,?,?,?,?)",
                (linked, item_id, location_id, quantity, decided, order_reference),
            )
        return linked

    def outcome(
        self,
        recommendation_id: str,
        *,
        receipt_date: dt.date | None = None,
        sales: float | None = None,
        stockout_days: int | None = None,
    ) -> bool:
        """Add what happened after a recommendation; False when the log does not know it."""
        content = json.dumps(
            {
                "receipt_date": None if receipt_date is None else receipt_date.isoformat(),
                "sales": sales,
                "stockout_days": stockout_days,
            }
        )
        with self._lock, self._connection:
            changed = self._connection.execute(
                "UPDATE recommendations SET outcome = ? WHERE recommendation_id = ?",
                (content, recommendation_id),
            )
            return changed.rowcount == 1

    def counts(self) -> dict[str, int]:
        with self._lock:
            recommendations = self._connection.execute(
                "SELECT COUNT(*) FROM recommendations"
            ).fetchone()[0]
            decisions, linked = self._connection.execute(
                "SELECT COUNT(*), COUNT(recommendation_id) FROM decisions"
            ).fetchone()
        return {
            "recommendations": int(recommendations),
            "decisions": int(decisions),
            "linked_decisions": int(linked),
        }

    def export(self) -> pd.DataFrame:
        """One row per recommendation: the state, every quantity, the decision, the outcome.

        ``planner_qty`` is the sum of the decisions linked to the
        recommendation, empty when none is. ``state`` is the request as JSON
        (open orders and recent sales included), for whoever builds features
        from it. Decisions linked to no recommendation are not in this table.
        """
        with self._lock:
            return pd.read_sql_query(
                "SELECT r.recommendation_id, r.created_at, r.item_id, r.location_id, r.as_of, "
                "r.on_hand, r.backlog, r.on_order, r.erp_suggested_qty, r.learned_qty, "
                "r.reference_qty, r.recommended_qty, r.source, r.flags, r.policy_version, "
                "d.planner_qty, d.decided_at, d.orders, r.outcome, r.state "
                "FROM recommendations r LEFT JOIN ("
                "  SELECT recommendation_id, SUM(quantity) AS planner_qty, "
                "         MIN(decided_at) AS decided_at, COUNT(*) AS orders "
                "  FROM decisions WHERE recommendation_id IS NOT NULL GROUP BY recommendation_id"
                ") d ON d.recommendation_id = r.recommendation_id "
                "ORDER BY r.created_at, r.rowid",
                self._connection,
            )


def export_log(log_path: Path, out: Path) -> int:
    """Write a decision log as a Parquet or CSV file; returns the number of rows."""
    if not log_path.is_file():
        raise FileNotFoundError(f"{log_path}: no decision log there")
    log = DecisionLog(log_path)
    try:
        frame = log.export()
    finally:
        log.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".csv":
        frame.to_csv(out, index=False, lineterminator="\n")
    else:
        frame.to_parquet(out, index=False)
    return len(frame)
