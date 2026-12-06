"""SQL RAG over veridian_legal.db using matter-scoped SQLite views and read-only guards."""

import re
import sqlite3
from pathlib import Path

from app.config import get_settings
from app.core.exceptions import AccessDeniedError, SQLValidationError
from app.logging_config import get_logger
from app.models.schemas import Role
from app.prompts.sql_prompts import (
    SQL_ANSWER_SYSTEM_PROMPT,
    build_sql_answer_user_prompt,
    build_sql_generation_system_prompt,
)
from app.services.llm import GroqLLMService

logger = get_logger(__name__)

_MATTER_PATTERN = re.compile(r"^(NONE|MTR-\d{3})$")
_FORBIDDEN_SQL_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX)\b",
    re.IGNORECASE,
)
_RAW_TABLE_PATTERN = re.compile(
    r"\b(contracts_register|litigation_cases|sqlite_master|sqlite_schema|sqlite_temp_master)\b",
    re.IGNORECASE,
)


def extract_sql(raw_output: str) -> str:
    """Extract a single SQL statement from raw LLM output (stripping markdown fences/prose)."""
    text = raw_output.strip()

    fenced = re.search(r"```(?:sql)?\s*(.*?)```", text, re.IGNORECASE | re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    else:
        match = re.search(r"\b(WITH|SELECT)\b", text, re.IGNORECASE)
        if match:
            text = text[match.start() :].strip()

    # Allow a single trailing semicolon, reject multiple statements.
    if text.endswith(";"):
        text = text[:-1].strip()
    return text


def validate_readonly_select(sql: str, role: Role) -> str:
    """Validate that `sql` is a single read-only SELECT against scoped views only."""
    cleaned = extract_sql(sql)
    if not cleaned:
        raise SQLValidationError("Empty SQL statement generated.")

    if ";" in cleaned:
        raise SQLValidationError("Multiple SQL statements are not permitted.")

    if "--" in cleaned or "/*" in cleaned:
        raise SQLValidationError("SQL comments are not permitted.")

    upper_start = cleaned.lstrip().upper()
    if not (upper_start.startswith("SELECT") or upper_start.startswith("WITH")):
        raise SQLValidationError("Only single SELECT queries are permitted.")

    if _FORBIDDEN_SQL_KEYWORDS.search(cleaned):
        raise SQLValidationError("Non-read-only SQL keyword detected.")

    if _RAW_TABLE_PATTERN.search(cleaned):
        raise SQLValidationError(
            "Queries must target scoped views only, never raw tables or system schemas."
        )

    if role != "general_counsel" and re.search(
        r"\bvisible_litigation_cases\b", cleaned, re.IGNORECASE
    ):
        raise SQLValidationError("Role is not authorized to query litigation views.")

    return cleaned


def _validate_allowed_matters(allowed_matters: list[str]) -> tuple[bool, list[str]]:
    """Validate matter identifiers before constructing scoped TEMP VIEW SQL."""
    if "*" in allowed_matters:
        return True, []
    permitted = ["NONE"]
    for matter in allowed_matters:
        if not _MATTER_PATTERN.match(matter):
            raise SQLValidationError(f"Invalid matter identifier: {matter}")
        if matter not in permitted:
            permitted.append(matter)
    return False, permitted


def _create_scoped_views(
    conn: sqlite3.Connection,
    allowed_matters: list[str],
    role: Role,
) -> None:
    """Create matter-scoped TEMP VIEWs over veridian_legal.db on a read-only connection."""
    is_wildcard, permitted = _validate_allowed_matters(allowed_matters)

    if is_wildcard:
        contracts_where = ""
        litigation_where = ""
    else:
        quoted = ", ".join(f"'{m}'" for m in permitted)
        contracts_where = f" WHERE matter_id IN ({quoted})"
        litigation_where = f" WHERE matter_id IN ({quoted})"

    conn.execute(
        f"CREATE TEMP VIEW visible_contracts AS SELECT * FROM contracts_register{contracts_where}"
    )
    if role == "general_counsel":
        conn.execute(
            f"CREATE TEMP VIEW visible_litigation_cases AS SELECT * FROM litigation_cases{litigation_where}"
        )


def _format_rows(columns: list[str], rows: list[tuple[object, ...]], max_rows: int = 50) -> str:
    """Format SQLite result rows as a compact readable table for the LLM."""
    if not rows:
        return "(0 rows returned)"
    header = " | ".join(columns)
    lines = [header, "-" * len(header)]
    for row in rows[:max_rows]:
        lines.append(" | ".join("NULL" if val is None else str(val) for val in row))
    if len(rows) > max_rows:
        lines.append(f"... ({len(rows) - max_rows} more rows truncated)")
    return "\n".join(lines)


def _install_readonly_authorizer(conn: sqlite3.Connection, role: Role) -> None:
    """Install SQLite C-level authorizer blocking writes and unauthorized tables."""
    allowed_actions = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}

    def authorizer(
        action_code: int,
        arg1: str | None,
        arg2: str | None,
        db_name: str | None,
        trigger_name: str | None,
    ) -> int:
        if action_code not in allowed_actions:
            return sqlite3.SQLITE_DENY
        if action_code == sqlite3.SQLITE_READ and arg1:
            if arg1.lower() == "litigation_cases" and role != "general_counsel":
                return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    conn.set_authorizer(authorizer)


def execute_scoped_sql(
    sql: str,
    allowed_matters: list[str],
    role: Role,
    db_path: Path,
) -> tuple[list[str], list[tuple[object, ...]]]:
    """Validate and execute a single SELECT against matter-scoped TEMP VIEWs."""
    validated_sql = validate_readonly_select(sql, role=role)
    uri = f"file:{db_path.resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        _create_scoped_views(conn, allowed_matters=allowed_matters, role=role)
        _install_readonly_authorizer(conn, role=role)
        cursor = conn.execute(validated_sql)
        columns = [desc[0] for desc in (cursor.description or [])]
        rows = cursor.fetchall()
        return columns, rows
    except sqlite3.Error as exc:
        raise SQLValidationError(f"SQL execution failed: {exc}") from exc
    finally:
        conn.close()


def sql_rag_chain(
    question: str,
    allowed_matters: list[str],
    *,
    role: Role | None = None,
    llm: GroqLLMService | None = None,
    db_path: Path | None = None,
) -> str:
    """Translate natural language -> scoped SQL -> read-only execution -> NL answer."""
    effective_role: Role = role or ("general_counsel" if "*" in allowed_matters else "corporate_counsel")
    if effective_role not in ("general_counsel", "corporate_counsel"):
        raise AccessDeniedError(f"Role '{effective_role}' is not authorized for SQL RAG.")

    settings = get_settings()
    active_llm = llm or GroqLLMService(settings)
    active_db = db_path or settings.sqlite_db_path

    # Step 1: Natural language -> SQL via LLM (showing scoped views only)
    sql_system_prompt = build_sql_generation_system_prompt(effective_role)
    raw_sql = active_llm.generate(system_prompt=sql_system_prompt, user_prompt=question, temperature=0.0)

    # Step 2: Clean & validate single read-only SELECT against scoped views
    cleaned_sql = validate_readonly_select(raw_sql, role=effective_role)
    logger.info("SQL RAG (%s, matters=%s) executing: %s", effective_role, allowed_matters, cleaned_sql)

    # Step 3: Execute against matter-scoped views & format answer via LLM
    columns, rows = execute_scoped_sql(
        cleaned_sql,
        allowed_matters=allowed_matters,
        role=effective_role,
        db_path=active_db,
    )
    rows_summary = _format_rows(columns, rows)
    logger.info("SQL RAG returned %d row(s)", len(rows))

    answer_prompt = build_sql_answer_user_prompt(
        question=question,
        sql=cleaned_sql,
        rows_summary=rows_summary,
    )
    return active_llm.generate(
        system_prompt=SQL_ANSWER_SYSTEM_PROMPT,
        user_prompt=answer_prompt,
        temperature=0.1,
    )
