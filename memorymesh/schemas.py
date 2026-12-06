from typing import Optional
from pydantic import BaseModel, Field


class ExtractedFact(BaseModel):
    subject: str = Field(description="The entity the fact is about")
    predicate: str = Field(description="The attribute or relationship")
    object: str = Field(description="The value or related entity")
    context: Optional[str] = Field(
        default=None,
        description="The environment or conditions where the fact applies"
    )
    valid_from: Optional[str] = Field(
        default=None,
        description="Start date of real-world validity in YYYY-MM-DD format"
    )
    valid_until: Optional[str] = Field(
        default=None,
        description="End date of real-world validity in YYYY-MM-DD format"
    )


class ExtractionResult(BaseModel):
    facts: list[ExtractedFact]
    notes: Optional[str] = None


from typing import Literal


class MemoryDecision(BaseModel):
    action: Literal[
        "ADD_NEW",
        "REPLACE",
        "MODIFY",
        "COEXIST",
        "REJECT"
    ] = Field(
        description="The proposed action for the incoming fact"
    )

    target_memory_id: Optional[int] = Field(
        default=None,
        description="ID of the existing memory affected, if applicable"
    )

    reason: str = Field(
        description="Clear explanation for the proposed decision"
    )

    relationship: Optional[str] = Field(
        default=None,
        description=(
            "Relationship between incoming and existing memory, "
            "such as SUPERSEDES, MODIFIES, CONTRADICTS, or SUPPORTS"
        )
    )


class DecisionAnalysis(BaseModel):
    decisions: list[MemoryDecision]