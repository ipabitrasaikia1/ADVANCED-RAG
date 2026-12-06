"""Phase 8 tests: SQL extraction, read-only validation, ethical-wall views, and sql_rag_chain."""

import pytest

from app.config import get_settings
from app.core.exceptions import AccessDeniedError, SQLValidationError
from app.services.sql_rag import (
    execute_scoped_sql,
    extract_sql,
    sql_rag_chain,
    validate_readonly_select,
)


class SequencedFakeLLM:
    """Returns sequential mocked responses for SQL generation -> NL answer synthesis."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> str:
        self.calls.append((system_prompt, user_prompt))
        return self.responses.pop(0)


def test_extract_sql_strips_markdown_fences_and_explanation() -> None:
    """Verify markdown fences and prose prefixes are cleanly stripped."""
    raw = "Here is the query:\n```sql\nSELECT COUNT(*) FROM visible_contracts;\n```"
    assert extract_sql(raw) == "SELECT COUNT(*) FROM visible_contracts"

    raw_inline = "Sure, you can run SELECT status, COUNT(*) FROM visible_contracts GROUP BY status;"
    assert (
        extract_sql(raw_inline)
        == "SELECT status, COUNT(*) FROM visible_contracts GROUP BY status"
    )


def test_validate_readonly_select_blocks_mutations_raw_tables_and_litigation_for_corporate() -> None:
    """Enforce single SELECT, no raw tables, and no litigation views for corporate_counsel."""
    assert (
        validate_readonly_select("SELECT COUNT(*) FROM visible_contracts;", "corporate_counsel")
        == "SELECT COUNT(*) FROM visible_contracts"
    )

    for bad_sql in [
        "DELETE FROM visible_contracts",
        "DROP TABLE contracts_register",
        "SELECT COUNT(*) FROM contracts_register",
        "SELECT * FROM visible_contracts; DROP TABLE visible_contracts",
        "SELECT * FROM visible_contracts -- comment",
        "PRAGMA table_info(contracts_register)",
        "SELECT COUNT(*) FROM visible_litigation_cases",
    ]:
        with pytest.raises(SQLValidationError):
            validate_readonly_select(bad_sql, "corporate_counsel")


def test_scoped_views_enforce_matter_wall_on_real_veridian_db() -> None:
    """adv.rao (MTR-017), adv.nair (MTR-031), empty [], and GC (*) must get exact scoped counts."""
    db_path = get_settings().sqlite_db_path

    _, rao_active = execute_scoped_sql(
        "SELECT COUNT(*), ROUND(SUM(contract_value_inr_lakh), 1) FROM visible_contracts WHERE status = 'Active'",
        allowed_matters=["MTR-017"],
        role="corporate_counsel",
        db_path=db_path,
    )
    _, nair_active = execute_scoped_sql(
        "SELECT COUNT(*), ROUND(SUM(contract_value_inr_lakh), 1) FROM visible_contracts WHERE status = 'Active'",
        allowed_matters=["MTR-031"],
        role="corporate_counsel",
        db_path=db_path,
    )
    _, none_only = execute_scoped_sql(
        "SELECT COUNT(*) FROM visible_contracts WHERE status = 'Under Review'",
        allowed_matters=[],
        role="corporate_counsel",
        db_path=db_path,
    )
    _, gc_under_review = execute_scoped_sql(
        "SELECT COUNT(*) FROM visible_contracts WHERE status = 'Under Review'",
        allowed_matters=["*"],
        role="general_counsel",
        db_path=db_path,
    )
    _, gc_lit = execute_scoped_sql(
        "SELECT COUNT(*) FROM visible_litigation_cases WHERE status = 'Open'",
        allowed_matters=["*"],
        role="general_counsel",
        db_path=db_path,
    )

    assert rao_active == [(31, 14124.9)]
    assert nair_active == [(27, 10194.9)]
    assert none_only == [(5,)]
    assert gc_under_review == [(7,)]
    assert gc_lit == [(23,)]


def test_sql_rag_chain_two_arg_signature_and_role_guard() -> None:
    """Verify sql_rag_chain(question, allowed_matters) executes end-to-end and blocks paralegals."""
    fake_llm = SequencedFakeLLM(
        [
            "```sql\nSELECT COUNT(*) AS cnt FROM visible_contracts WHERE status = 'Active';\n```",
            "There are 31 active contracts.",
        ]
    )
    answer = sql_rag_chain(
        "How many contracts are Active?",
        ["MTR-017"],
        llm=fake_llm,  # type: ignore[arg-type]
    )
    assert "31" in answer
    assert "contracts_register" not in fake_llm.calls[0][0]
    assert "visible_litigation_cases" not in fake_llm.calls[0][0]
    assert "31" in fake_llm.calls[1][1]

    with pytest.raises(AccessDeniedError):
        sql_rag_chain("How many contracts?", ["MTR-017"], role="paralegal", llm=fake_llm)  # type: ignore[arg-type]
