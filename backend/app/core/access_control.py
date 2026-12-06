"""Role-based access control (RBAC) and matter-level ethical wall enforcement."""

import re

from qdrant_client import models

from app.models.schemas import CollectionName, Role, UserIdentity

ROLE_COLLECTIONS: dict[Role, list[CollectionName]] = {
    "corporate_counsel": ["contracts", "ip", "general"],
    "litigation_counsel": ["litigation", "ip", "general"],
    "compliance_officer": ["compliance", "general"],
    "paralegal": ["contracts", "general"],
    "general_counsel": ["general", "contracts", "litigation", "compliance", "ip"],
}

SQL_ALLOWED_ROLES: set[Role] = {"general_counsel", "corporate_counsel"}

# Domain keywords used to give clear role-restriction messages without leaking matter existence.
_COLLECTION_DOMAIN_PATTERNS: dict[CollectionName, tuple[str, ...]] = {
    "litigation": (
        r"\blitigation\b",
        r"\bsettlement\s+(authority|approval|limit|limits|matrix|rule|rules)\b",
        r"\bcourt\s+filing\b",
        r"\blimitation\s+(guide|period|act)\b",
        r"\blegal\s+hold\b",
        r"\bsection\s*12a\b",
        r"\boutside\s+counsel\b",
        r"\bclaim\s+amount\b",
        r"\bhearing\s+date\b",
    ),
    "compliance": (
        r"\banti[- ]?bribery\b",
        r"\bcorruption\b",
        r"\bdpdp\b",
        r"\bdata\s+fiduciary\b",
        r"\binsider\s+trading\b",
        r"\bpre[- ]?clearance\b",
        r"\bupsi\b",
        r"\btrading\s+window\b",
        r"\bwhistleblower\b",
        r"\bhotline\s+complaint\b",
    ),
    "ip": (
        r"\btrademark\b",
        r"\btm-\d+\b",
        r"\bpatent\b",
        r"\bin\s*512345\b",
        r"\binvention\s+disclosure\b",
        r"\bbrand\s+protection\b",
    ),
    "contracts": (
        r"\bcontract\s+review\s+playbook\b",
        r"\bvendor\s+msa\b",
        r"\bnda\s+clause\b",
        r"\bcontracts?_register\b",
    ),
}

_ANALYTICAL_PATTERNS: tuple[str, ...] = (
    r"\bhow\s+many\s+(?:\w+\s+){0,2}(contracts|cases)\b",
    r"\bcount\s+(?:of\s+)?(?:\w+\s+){0,2}(contracts|cases)\b",
    r"\btotal\s+(?:\w+\s+){0,2}(exposure|claim|value|contract\s+value|contracts|cases)\b",
    r"\b(sum|average)\s+(?:of\s+)?(?:\w+\s+){0,2}(value|claim|exposure|contracts|cases)\b",
    r"\b(contracts|cases)\s+(?:that\s+)?(expire|expiring|are\s+under\s+review|are\s+active|are\s+open)\b",
    r"\b(expire|expiring)\s+(?:in\s+the\s+)?(next|this)\b",
    r"\blist\s+(?:all\s+)?(?:the\s+)?(?:\w+\s+){0,2}(contracts|cases)\b",
    r"\bwhich\s+(?:\w+\s+){0,2}(contracts|cases)\b",
    r"\b(exposure|claim\s+amount)\s+in\s+(open|closed|settled|stayed)\s+cases\b",
    r"\b(group\s+by|broken\s+down\s+by|per\s+(business\s+unit|risk\s+tier|forum|status))\b",
)

_LITIGATION_SQL_PATTERNS: tuple[str, ...] = (
    r"\blitigation_cases\b",
    r"\bopen\s+cases\b",
    r"\bcases\b",
    r"\bclaim\s+amount\b",
    r"\bdefendant\b",
    r"\bplaintiff\b",
    r"\bhearing\b",
    r"\bexposure\b",
    r"\bforum\b",
)


def get_allowed_collections(role: Role) -> list[CollectionName]:
    """Return collections accessible to the given role."""
    return list(ROLE_COLLECTIONS[role])


def is_analytical_question(question: str) -> bool:
    """Detect whether a question asks for structured counts, sums, or register lookups."""
    q_lower = question.lower()
    return any(re.search(pat, q_lower) for pat in _ANALYTICAL_PATTERNS)


def check_role_restriction(question: str, user: UserIdentity) -> tuple[bool, str | None]:
    """Check whether the question targets a collection or SQL table forbidden to user.role.

    Never names confidential matters—only names the user's role and allowed collections.
    """
    q_lower = question.lower()
    allowed = get_allowed_collections(user.role)
    allowed_str = ", ".join(allowed)

    # 1. Analytical / SQL RAG role restrictions
    if is_analytical_question(question):
        if user.role not in SQL_ALLOWED_ROLES:
            return (
                True,
                f"As a {user.role}, you don't have access to structured contract or litigation "
                f"database analytics. I can only answer document questions from the {allowed_str} collections.",
            )
        if user.role == "corporate_counsel" and any(
            re.search(pat, q_lower) for pat in _LITIGATION_SQL_PATTERNS
        ):
            return (
                True,
                f"As a {user.role}, you don't have access to litigation cases or litigation documents. "
                f"I can only answer questions from the {allowed_str} collections and the contracts register.",
            )

    # 2. Collection-level domain restrictions
    for collection, patterns in _COLLECTION_DOMAIN_PATTERNS.items():
        if collection not in allowed and any(re.search(pat, q_lower) for pat in patterns):
            return (
                True,
                f"As a {user.role}, you don't have access to {collection} documents. "
                f"I can only answer questions from the {allowed_str} collections.",
            )

    return False, None


def build_qdrant_access_filter(user: UserIdentity) -> models.Filter:
    """Translate the assignment's AND/OR visibility rule into a Qdrant Filter.

    visible(chunk, user) =
          chunk.collection is allowed for user.role
      AND user.role is in chunk.access_roles
      AND (chunk.matter_id == "NONE" OR chunk.matter_id in user.matters OR "*" in user.matters)
    """
    allowed_collections = get_allowed_collections(user.role)

    conditions: list[models.Condition] = [
        models.FieldCondition(
            key="collection",
            match=models.MatchAny(any=allowed_collections),
        ),
        models.FieldCondition(
            key="access_roles",
            match=models.MatchAny(any=[user.role]),
        ),
    ]

    if "*" not in user.matters:
        permitted_matters = ["NONE", *user.matters]
        conditions.append(
            models.FieldCondition(
                key="matter_id",
                match=models.MatchAny(any=permitted_matters),
            )
        )

    return models.Filter(must=conditions)
