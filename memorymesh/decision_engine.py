import json
import os
import re

from google import genai
from google.genai import types

from memorymesh.schemas import (
    ExtractedFact,
    DecisionAnalysis
)


def normalize_text(value: str) -> str:
    """Normalize text for conservative duplicate comparison."""
    value = value.casefold().strip()
    value = re.sub(r"[^\w\s.-]", "", value)
    value = re.sub(r"\s+", " ", value)
    return value


def find_exact_duplicate(fact, memories):
    """
    Detect exact duplicate facts.

    This is intentionally conservative. Semantic duplicates
    will be handled in a later improvement.
    """

    incoming_subject = normalize_text(fact.subject)
    incoming_predicate = normalize_text(fact.predicate)
    incoming_object = normalize_text(fact.object)
    incoming_context = normalize_text(fact.context or "")

    for memory in memories:

        same_subject = (
            normalize_text(memory["subject"]) == incoming_subject
        )

        same_predicate = (
            normalize_text(memory["predicate"]) == incoming_predicate
        )

        same_object = (
            normalize_text(memory["object"]) == incoming_object
        )

        same_context = (
            normalize_text(memory.get("context") or "")
            == incoming_context
        )

        if (
            same_subject
            and same_predicate
            and same_object
            and same_context
            and memory["status"] == "current"
        ):
            return memory

    return None


def find_related_memories(fact, memories):
    """
    Initial candidate matching.

    Match by normalized subject. This deliberately favours
    precision over broad semantic matching for the first version.
    """

    incoming_subject = normalize_text(fact.subject)

    return [
        memory
        for memory in memories
        if normalize_text(memory["subject"]) == incoming_subject
        and memory["status"] == "current"
    ]


def analyse_fact(fact: ExtractedFact, memories):
    """
    Analyse an incoming fact against existing memories.
    Does not modify the database.
    """

    duplicate = find_exact_duplicate(fact, memories)

    if duplicate:
        return {
            "action": "DUPLICATE",
            "target_memory_id": duplicate["memory_id"],
            "reason": "An identical current fact already exists.",
            "relationship": "DUPLICATE_OF"
        }

    candidates = find_related_memories(fact, memories)

    if not candidates:
        return {
            "action": "ADD_NEW",
            "target_memory_id": None,
            "reason": "No related current memory was found.",
            "relationship": None
        }

    api_key = os.getenv("GEMINI_API_KEY")
    model = os.getenv("LLM_MODEL")

    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing.")

    client = genai.Client(api_key=api_key)

    candidate_data = [
        {
            "memory_id": memory["memory_id"],
            "subject": memory["subject"],
            "predicate": memory["predicate"],
            "object": memory["object"],
            "context": memory.get("context"),
            "valid_from": memory.get("valid_from"),
            "valid_until": memory.get("valid_until")
        }
        for memory in candidates
    ]

    prompt = f"""
You are the decision analysis component of MemoryMesh.

Compare ONE incoming fact with the existing memory candidates.

INCOMING FACT:
{fact.model_dump_json()}

EXISTING MEMORY CANDIDATES:
{json.dumps(candidate_data, indent=2)}

Choose exactly one action:

REPLACE:
The incoming fact establishes a new value for the same
entity, attribute, and applicable context, superseding
an existing fact.

MODIFY:
The incoming fact corrects or enriches an existing memory
without representing a distinct new state.

COEXIST:
Both facts can be true, for example because their contexts,
time periods, scopes, or conditions differ.

REJECT:
The incoming fact is unusable, invalid, or unsupported
enough that it should not enter trusted memory.

Do not choose REPLACE merely because two values differ.
Check subject, predicate, context, and temporal meaning.

If uncertain, do not recommend a destructive change.
Prefer COEXIST when both facts may be valid, or REJECT
when the incoming information is unusable.

Rules:
- Select a target_memory_id from the candidates for
  REPLACE or MODIFY.
- COEXIST may refer to a candidate if relevant.
- REJECT may have no target.
- Explain your reasoning.
- Do not invent dates or evidence.
- Return exactly one decision.
"""

    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=DecisionAnalysis,
            temperature=0
        )
    )

    if not response.text:
        raise ValueError("Gemini returned an empty decision response.")

    analysis = DecisionAnalysis.model_validate_json(response.text)

    if len(analysis.decisions) != 1:
        raise ValueError("Expected exactly one decision.")

    decision = analysis.decisions[0]

    if decision.action in {"REPLACE", "MODIFY"}:
        candidate_ids = {
            memory["memory_id"] for memory in candidates
        }

        if decision.target_memory_id not in candidate_ids:
            raise ValueError(
                "Gemini selected a target outside the candidate memories."
            )

    return decision.model_dump()