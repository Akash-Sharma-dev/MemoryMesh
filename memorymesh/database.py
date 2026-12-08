import sqlite3
from pathlib import Path
from datetime import datetime, timezone
import json


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "memorymesh.db"


from contextlib import contextmanager

@contextmanager
def get_connection():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")

    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_database():
    with get_connection() as conn:

        # Existing memory table. Kept compatible with our first milestone.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                memory_id INTEGER PRIMARY KEY AUTOINCREMENT,
                subject TEXT NOT NULL,
                predicate TEXT NOT NULL,
                object TEXT NOT NULL,
                context TEXT,
                valid_from TEXT,
                valid_until TEXT,
                recorded_at TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'current'
            )
        """)

        # One source record for each submitted statement.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sources (
                source_id INTEGER PRIMARY KEY AUTOINCREMENT,
                submission_id TEXT NOT NULL UNIQUE,
                original_statement TEXT NOT NULL,
                source_label TEXT,
                source_type TEXT NOT NULL DEFAULT 'user_statement',
                recorded_at TEXT NOT NULL
            )
        """)

        # Connects memories to their supporting source records.
        # This supports multiple sources for one memory in the future.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS memory_sources (
                memory_id INTEGER NOT NULL,
                source_id INTEGER NOT NULL,

                PRIMARY KEY (memory_id, source_id),

                FOREIGN KEY (memory_id)
                    REFERENCES memories(memory_id),

                FOREIGN KEY (source_id)
                    REFERENCES sources(source_id)
            )
        """)

        # Adds the decision history table
        # This table records the decision, the reason, the incoming fact, and the state before and after an operation.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS decision_history (
                decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_id INTEGER NOT NULL,
                action TEXT NOT NULL,
                target_memory_id INTEGER,
                incoming_fact TEXT NOT NULL,
                previous_state TEXT,
                resulting_state TEXT,
                relationship TEXT,
                reason TEXT NOT NULL,
                created_at TEXT NOT NULL,

                FOREIGN KEY (source_id)
                    REFERENCES sources(source_id),

                FOREIGN KEY (target_memory_id)
                    REFERENCES memories(memory_id)
            )
        """)

        # Stores explicit relationships between memory records.
        # Example: a newer memory SUPERSEDES an older memory.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS memory_relationships (
                relationship_id INTEGER PRIMARY KEY AUTOINCREMENT,

                source_memory_id INTEGER NOT NULL,
                target_memory_id INTEGER NOT NULL,

                relationship_type TEXT NOT NULL,
                source_id INTEGER,
                created_at TEXT NOT NULL,

                UNIQUE (
                    source_memory_id,
                    target_memory_id,
                    relationship_type
                ),

                FOREIGN KEY (source_memory_id)
                    REFERENCES memories(memory_id),

                FOREIGN KEY (target_memory_id)
                    REFERENCES memories(memory_id),

                FOREIGN KEY (source_id)
                    REFERENCES sources(source_id)
            )
        """)


def save_extraction(
    facts,
    original_statement: str,
    source_label: str | None,
    submission_id: str
):
    """
    Save one extraction as a single database transaction.

    The unique submission_id prevents the same confirmed
    extraction from creating duplicate records if the
    confirmation action is accidentally repeated.
    """

    recorded_at = datetime.now(timezone.utc).isoformat()

    with get_connection() as conn:

        # Check whether this exact extraction was already saved.
        existing = conn.execute("""
            SELECT source_id
            FROM sources
            WHERE submission_id = ?
        """, (submission_id,)).fetchone()

        if existing:
            source_id = existing["source_id"]

            rows = conn.execute("""
                SELECT memory_id
                FROM memory_sources
                WHERE source_id = ?
            """, (source_id,)).fetchall()

            return {
                "saved": False,
                "duplicate_submission": True,
                "memory_ids": [row["memory_id"] for row in rows]
            }

        # Create source record.
        cursor = conn.execute("""
            INSERT INTO sources (
                submission_id,
                original_statement,
                source_label,
                source_type,
                recorded_at
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            submission_id,
            original_statement,
            source_label or None,
            "user_statement",
            recorded_at
        ))

        source_id = cursor.lastrowid
        memory_ids = []

        # Save all extracted facts and link them to the source.
        for fact in facts:

            cursor = conn.execute("""
                INSERT INTO memories (
                    subject,
                    predicate,
                    object,
                    context,
                    valid_from,
                    valid_until,
                    recorded_at,
                    status
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                fact.subject,
                fact.predicate,
                fact.object,
                fact.context,
                fact.valid_from,
                fact.valid_until,
                recorded_at,
                "current"
            ))

            memory_id = cursor.lastrowid
            memory_ids.append(memory_id)

            conn.execute("""
                INSERT INTO memory_sources (
                    memory_id,
                    source_id
                )
                VALUES (?, ?)
            """, (memory_id, source_id))

        return {
            "saved": True,
            "duplicate_submission": False,
            "memory_ids": memory_ids
        }


def get_all_memories():
    with get_connection() as conn:

        rows = conn.execute("""
            SELECT
                m.memory_id,
                m.subject,
                m.predicate,
                m.object,
                m.context,
                m.valid_from,
                m.valid_until,
                m.recorded_at,
                m.status,

                GROUP_CONCAT(
                    DISTINCT s.source_label
                ) AS source_labels,

                GROUP_CONCAT(
                    DISTINCT s.original_statement
                ) AS original_statements,

                GROUP_CONCAT(
                    DISTINCT s.source_id
                ) AS source_ids

            FROM memories m

            LEFT JOIN memory_sources ms
                ON m.memory_id = ms.memory_id

            LEFT JOIN sources s
                ON ms.source_id = s.source_id

            GROUP BY m.memory_id

            ORDER BY m.memory_id DESC
        """).fetchall()

        return [dict(row) for row in rows]


def get_all_sources():
    with get_connection() as conn:

        rows = conn.execute("""
            SELECT *
            FROM sources
            ORDER BY source_id DESC
        """).fetchall()

        return [dict(row) for row in rows]


def get_current_memory(conn, memory_id):
    """
    Retrieve an existing memory and ensure it is current.

    Shared validation for operations that modify or replace
    an existing memory.
    """

    memory = conn.execute("""
        SELECT *
        FROM memories
        WHERE memory_id = ?
    """, (memory_id,)).fetchone()

    if memory is None:
        raise ValueError(
            f"Memory {memory_id} does not exist."
        )

    if memory["status"] != "current":
        raise ValueError(
            f"Memory {memory_id} is not current."
        )

    return dict(memory)

def execute_decisions(
    facts,
    decisions,
    original_statement,
    source_label,
    submission_id
):
    """
    Execute analysed decisions atomically.

    facts and decisions must be lists of dictionaries
    in the same order.
    """

    if len(facts) != len(decisions):
        raise ValueError("Facts and decisions count do not match.")


    # Prevent multiple state-changing decisions from
    # targeting the same existing memory in one batch.
    # Validate decision structure before starting database operations.

    supported_actions = {
        "ADD_NEW",
        "REPLACE",
        "MODIFY",
        "COEXIST",
        "REJECT",
        "DUPLICATE"
    }

    modified_targets = set()

    for decision in decisions:

        action = decision.get("action")
        target_id = decision.get("target_memory_id")
        reason = decision.get("reason")

        # Validate action.
        if action not in supported_actions:
            raise ValueError(
                f"Unsupported decision action: {action}"
            )

        # Every decision must have an explanation.
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(
                f"{action} decision requires a non-empty reason."
            )

        # ADD_NEW must not target an existing memory.
        if action == "ADD_NEW" and target_id is not None:
            raise ValueError(
                "ADD_NEW decision must not have a target memory ID."
            )

        # REPLACE and MODIFY require an existing target.
        if action in {"REPLACE", "MODIFY"}:

            if target_id is None:
                raise ValueError(
                    f"{action} decision requires a target memory ID."
                )

            if target_id in modified_targets:
                raise ValueError(
                    f"Multiple decisions attempt to modify "
                    f"memory {target_id} in the same batch."
                )

            modified_targets.add(target_id)

        # DUPLICATE must reference an existing memory.
        if action == "DUPLICATE" and target_id is None:
            raise ValueError(
                "DUPLICATE decision requires a target memory ID."
            )

        # COEXIST must reference an existing memory.
        if action == "COEXIST" and target_id is None:
            raise ValueError(
                "COEXIST decision requires a target memory ID."
            )


    recorded_at = datetime.now(timezone.utc).isoformat()
    results = []

    with get_connection() as conn:

        # Protect against repeated execution of the same submission.
        existing = conn.execute("""
            SELECT source_id
            FROM sources
            WHERE submission_id = ?
        """, (submission_id,)).fetchone()

        if existing:
            return {
                "executed": False,
                "duplicate_submission": True,
                "results": []
            }

        
        # Validate all referenced memories before making any writes.
        for decision in decisions:

            action = decision["action"]
            target_id = decision.get("target_memory_id")

            if action in {"REPLACE", "MODIFY", "DUPLICATE", "COEXIST"}:
                get_current_memory(conn, target_id)


        # Store the original information once for this submission.
        cursor = conn.execute("""
            INSERT INTO sources (
                submission_id,
                original_statement,
                source_label,
                source_type,
                recorded_at
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            submission_id,
            original_statement,
            source_label or None,
            "user_statement",
            recorded_at
        ))

        source_id = cursor.lastrowid

        for fact, decision in zip(facts, decisions):

            action = decision["action"]
            target_id = decision.get("target_memory_id")
            reason = decision["reason"]
            relationship = decision.get("relationship")

            previous_state = None
            resulting_state = None
            memory_id = None

            if action in {"ADD_NEW", "COEXIST"}:

                cursor = conn.execute("""
                    INSERT INTO memories (
                        subject, predicate, object, context,
                        valid_from, valid_until, recorded_at, status
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    fact["subject"],
                    fact["predicate"],
                    fact["object"],
                    fact.get("context"),
                    fact.get("valid_from"),
                    fact.get("valid_until"),
                    recorded_at,
                    "current"
                ))

                memory_id = cursor.lastrowid

                conn.execute("""
                    INSERT INTO memory_sources (memory_id, source_id)
                    VALUES (?, ?)
                """, (memory_id, source_id))

                resulting_state = {
                    "memory_id": memory_id,
                    "status": "current",
                    "fact": fact
                }


                # Persist the relationship for COEXIST decisions.
                if action == "COEXIST" and target_id is not None:

                    conn.execute("""
                        INSERT OR IGNORE INTO memory_relationships (
                            source_memory_id,
                            target_memory_id,
                            relationship_type,
                            source_id,
                            created_at
                        )
                        VALUES (?, ?, ?, ?, ?)
                    """, (
                        memory_id,
                        target_id,
                        relationship or "RELATED_TO",
                        source_id,
                        recorded_at
                    ))



            elif action == "REPLACE":

                old = get_current_memory(conn, target_id)

                previous_state = old

                # Preserve existing context if the incoming fact
                # does not explicitly provide a new context.
                incoming_context = (
                    fact.get("context") or old["context"]
                )

                # Preserve the existing canonical predicate when
                # the incoming predicate is missing.
                incoming_predicate = (
                    fact.get("predicate") or old["predicate"]
                )

                # Mark the old memory as historical.
                # The incoming valid_from becomes its end boundary.
                conn.execute("""
                    UPDATE memories
                    SET status = 'historical',
                        valid_until = COALESCE(?, valid_until)
                    WHERE memory_id = ?
                """, (
                    fact.get("valid_from"),
                    target_id
                ))

                # Insert the replacement as a new memory.
                cursor = conn.execute("""
                    INSERT INTO memories (
                        subject, predicate, object, context,
                        valid_from, valid_until, recorded_at, status
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    fact["subject"],
                    incoming_predicate,
                    fact["object"],
                    incoming_context,
                    fact.get("valid_from"),
                    fact.get("valid_until"),
                    recorded_at,
                    "current"
                ))

                memory_id = cursor.lastrowid

                # Attach the incoming source to the new memory.
                conn.execute("""
                    INSERT INTO memory_sources (memory_id, source_id)
                    VALUES (?, ?)
                """, (memory_id, source_id))



                # Create a persistent relationship between
                # the new memory and the old memory.
                if relationship:
                    conn.execute("""
                        INSERT OR IGNORE INTO memory_relationships (
                            source_memory_id,
                            target_memory_id,
                            relationship_type,
                            source_id,
                            created_at
                        )
                        VALUES (?, ?, ?, ?, ?)
                    """, (
                        memory_id,
                        target_id,
                        relationship,
                        source_id,
                        recorded_at
                    ))


                resulting_state = {
                    "old_memory_id": target_id,
                    "new_memory_id": memory_id,
                    "old_status": "historical",
                    "new_status": "current"
                }

            elif action == "MODIFY":

                old = get_current_memory(conn, target_id)

                previous_state = old

                conn.execute("""
                   UPDATE memories
                   SET subject = ?,
                       predicate = ?,
                       object = ?,
                       context = COALESCE(?, context),
                       valid_from = COALESCE(?, valid_from),
                       valid_until = COALESCE(?, valid_until)
                    WHERE memory_id = ?
""", (
                    fact["subject"],
                    fact["predicate"],
                    fact["object"],
                    fact.get("context"),
                    fact.get("valid_from"),
                    fact.get("valid_until"),
                    target_id
                ))

                memory_id = target_id

                conn.execute("""
                    INSERT OR IGNORE INTO memory_sources (memory_id, source_id)
                    VALUES (?, ?)
                """, (memory_id, source_id))

                resulting_state = {
                    "memory_id": memory_id,
                    "status": "current",
                    "fact": fact
                }

            elif action == "DUPLICATE":

                old = get_current_memory(conn, target_id)

                previous_state = dict(old)
                memory_id = target_id

                # Preserve the additional source evidence.
                conn.execute("""
                    INSERT OR IGNORE INTO memory_sources (memory_id, source_id)
                    VALUES (?, ?)
                """, (memory_id, source_id))

                resulting_state = {
                    "memory_id": memory_id,
                    "source_added": True
                }

            elif action == "REJECT":

                resulting_state = {
                    "stored_as_trusted_memory": False
                }

            else:
                raise ValueError(f"Unsupported decision action: {action}")

          
            history_target_id = (
                target_id
                if action in {"REPLACE", "MODIFY", "DUPLICATE", "COEXIST"}
                else memory_id
            )
          
            # Record every operation, including rejection.
            conn.execute("""
                INSERT INTO decision_history (
                    source_id,
                    action,
                    target_memory_id,
                    incoming_fact,
                    previous_state,
                    resulting_state,
                    relationship,
                    reason,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                source_id,
                action,
                history_target_id,
                json.dumps(fact),
                json.dumps(previous_state) if previous_state else None,
                json.dumps(resulting_state),
                relationship,
                reason,
                recorded_at
            ))

            results.append({
                "action": action,
                "memory_id": memory_id,
                "target_memory_id": target_id
            })

    return {
        "executed": True,
        "duplicate_submission": False,
        "source_id": source_id,
        "results": results
    }