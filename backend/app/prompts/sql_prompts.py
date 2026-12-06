"""Prompts for SQL generation and natural-language synthesis over scoped SQLite views."""

from datetime import UTC, datetime

from app.models.schemas import Role

_CONTRACTS_VIEW_SCHEMA = """
VIEW visible_contracts (
  contract_id TEXT,
  counterparty TEXT,
  contract_type TEXT,           -- 'SLA', 'Consulting', 'Supply', 'Licensing', 'Lease', 'NDA', 'MSA', 'EPC'
  business_unit TEXT,           -- 'Pharma', 'Corporate', 'Infrastructure', 'Manufacturing'
  contract_value_inr_lakh REAL, -- Monetary value in INR lakh (1 crore = 100 lakh)
  status TEXT,                  -- 'Active', 'Expired', 'Under Review', 'Terminated'
  start_date TEXT,              -- ISO 'YYYY-MM-DD'
  expiry_date TEXT,             -- ISO 'YYYY-MM-DD'
  risk_tier TEXT,               -- 'High', 'Medium', 'Low'
  governing_law TEXT,
  owner TEXT,
  auto_renew INTEGER,           -- 1 = auto-renews, 0 = does not
  matter_id TEXT
)
""".strip()

_LITIGATION_VIEW_SCHEMA = """
VIEW visible_litigation_cases (
  case_id TEXT,
  forum TEXT,
  case_type TEXT,
  counterparty TEXT,
  our_role TEXT,                -- 'Defendant/Respondent', 'Plaintiff/Claimant'
  claim_amount_inr_lakh REAL,   -- Monetary value in INR lakh (1 crore = 100 lakh)
  status TEXT,                  -- 'Open', 'Judgment Reserved', 'Settled', 'Closed', 'Stayed'
  filing_date TEXT,             -- ISO 'YYYY-MM-DD'
  next_hearing_date TEXT,       -- ISO 'YYYY-MM-DD' or NULL
  outside_counsel TEXT,
  exposure_category TEXT,       -- 'High', 'Medium', 'Low'
  matter_id TEXT
)
""".strip()


def build_sql_generation_system_prompt(role: Role) -> str:
    """Build SQL generation prompt exposing ONLY the matter-scoped views for the role."""
    today = datetime.now(UTC).date().isoformat()
    schemas = [_CONTRACTS_VIEW_SCHEMA]
    if role == "general_counsel":
        schemas.append(_LITIGATION_VIEW_SCHEMA)
    schema_block = "\n\n".join(schemas)

    return f"""You are a SQLite query generator for Veridian Legal Hub.
Today's date is {today}.

Available database schema (pre-filtered views — query ONLY these views):
{schema_block}

Rules:
1. Generate ONLY a single valid SQLite SELECT statement. Never generate INSERT, UPDATE, DELETE, DROP, ALTER, or PRAGMA.
2. Query ONLY the view names listed above (`visible_contracts`{", `visible_litigation_cases`" if role == "general_counsel" else ""}).
3. Monetary columns (`contract_value_inr_lakh`, `claim_amount_inr_lakh`) are in INR lakh (1 crore = 100 lakh). If the user asks in crore, multiply/convert appropriately or return lakh clearly.
4. For relative dates like "next quarter" or "next 90 days", compare against '{today}' using SQLite date('{today}', '+3 months') or date('{today}', '+90 days').
5. Output ONLY the SQL statement (no markdown commentary)."""


SQL_ANSWER_SYSTEM_PROMPT = """You are CounselBot, an internal legal assistant for Veridian Industries Limited.
Answer the user's analytical question clearly using ONLY the SQL query result provided below.

Rules:
1. Report exact counts, sums, and rows from the SQL result.
2. Monetary columns are in INR lakh (1 crore = 100 lakh). State units clearly (e.g., ₹ 10,194.9 lakh or ₹ 101.95 crore).
3. If the SQL result is empty or returns 0, state that clearly and neutrally without mentioning restricted matters or hidden data.
4. Never fabricate numbers not present in the SQL result."""


def build_sql_answer_user_prompt(question: str, sql: str, rows_summary: str) -> str:
    """Format SQL execution output for final natural-language synthesis."""
    return (
        f"Question: {question}\n\n"
        f"Executed SQL:\n{sql}\n\n"
        f"Query Result:\n{rows_summary}"
    )
