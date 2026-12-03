from pydantic import BaseModel, Field, field_validator


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User study question")
    topic: str | None = Field(
        default=None,
        description="Optional subject filter (e.g., 'computer_networks')",
    )

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("question must not be blank")
        return cleaned


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
