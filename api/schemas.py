from pydantic import BaseModel, Field, field_validator


class SyncRequest(BaseModel):
    folder_id: str | None = None
    async_mode: bool = False


class AskFilters(BaseModel):
    folders: list[str] | None = None
    file_types: list[str] | None = None
    doc_ids: list[str] | None = None
    exclude_archive: bool = True
    # Metadata filter demo only — in production, derive this from verified auth claims.
    include_restricted: bool = False


class AskRequest(BaseModel):
    query: str = Field(min_length=2, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=15)
    filters: AskFilters = Field(default_factory=AskFilters)

    @field_validator("query")
    @classmethod
    def strip_query(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Query must contain at least 2 non-space characters.")
        return cleaned
