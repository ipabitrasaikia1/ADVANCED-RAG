"""Core Pydantic schemas aligned with the CounselBot assignment specification."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Role = Literal[
    "general_counsel",
    "corporate_counsel",
    "litigation_counsel",
    "compliance_officer",
    "paralegal",
]

CollectionName = Literal["general", "contracts", "litigation", "compliance", "ip"]
ChunkType = Literal["text", "table", "heading", "code"]
AccessStatus = Literal["ok", "role_restricted", "no_accessible_results"]
RetrievalType = Literal["hybrid_rag", "sql_rag"]


class ChunkMetadata(BaseModel):
    """Required metadata schema for every vector store point."""

    source_document: str
    collection: CollectionName
    access_roles: list[Role] = Field(..., min_length=1)
    matter_id: str = Field(
        ...,
        pattern=r"^(NONE|MTR-\d{3})$"
    )
    section_title: str
    chunk_type: ChunkType


class UserIdentity(BaseModel):
    """Authenticated user identity derived strictly from server-side token/seed."""

    username: str
    display_name: str
    role: Role
    matters: list[str]
    accessible_collections: list[CollectionName] = Field(default_factory=list)


class LoginRequest(BaseModel):
    """Credentials payload for POST /login."""

    username: str = Field(..., min_length=1)
    password: str = Field(..., min_length=1)


class LoginResponse(BaseModel):
    """Response payload for POST /login."""

    access_token: str
    token_type: Literal["bearer"] = "bearer"
    user: UserIdentity


class SourceCitation(BaseModel):
    """Citation returned in ChatResponse.sources for document-based answers."""

    source_document: str
    section_title: str
    collection: CollectionName


class RetrievedChunk(BaseModel):
    """Chunk returned from vector retrieval or reranking with relevance score."""

    chunk_id: str
    score: float
    text: str
    metadata: ChunkMetadata

    def to_citation(self) -> SourceCitation:
        """Convert chunk metadata into an API-ready source citation."""
        return SourceCitation(
            source_document=self.metadata.source_document,
            section_title=self.metadata.section_title,
            collection=self.metadata.collection,
        )


class ChatRequest(BaseModel):
    """Request payload for POST /chat.

    Rejects extra fields (such as spoofed 'role' or 'matters') at the schema boundary.
    """

    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=1, max_length=2000)

    @field_validator("question")
    @classmethod
    def strip_and_require_non_blank(cls, value: str) -> str:
        """Prevent whitespace-only questions."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question cannot be blank.")
        return cleaned


class ChatResponse(BaseModel):
    """Exact response schema required by Component 5 of the assignment."""

    answer: str
    sources: list[SourceCitation] = Field(default_factory=list)
    retrieval_type: RetrievalType
    role: Role
    access_status: AccessStatus
