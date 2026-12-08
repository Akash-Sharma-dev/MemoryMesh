
import re
import json
from datetime import datetime
from zoneinfo import ZoneInfo

from memorymesh.schemas import (
    ExtractedFact,
    DecisionAnalysis
)

from memorymesh.llm_client import generate_structured_response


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

    # ----------------------------------
    # STEP 1: EXACT DUPLICATE DETECTION
    # ----------------------------------

    duplicate = find_exact_duplicate(fact, memories)

    if duplicate:
        return {
            "action": "DUPLICATE",
            "target_memory_id": duplicate["memory_id"],
            "reason": "An identical current fact already exists.",
            "relationship": "DUPLICATE_OF"
        }

    # ----------------------------------
    # STEP 2: FIND RELATED MEMORIES
    # ----------------------------------

    candidates = find_related_memories(fact, memories)

    if not candidates:
        return {
            "action": "ADD_NEW",
            "target_memory_id": None,
            "reason": "No related current memory was found.",
            "relationship": None
        }

    # ----------------------------------
    # STEP 3: PREPARE CANDIDATE DATA
    # ----------------------------------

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

    current_date = datetime.now(ZoneInfo("Asia/Kolkata")).date().isoformat()
    # ----------------------------------
    # STEP 4: DECISION ANALYSIS PROMPT
    # ----------------------------------

    prompt = f"""
You are the decision analysis component of MemoryMesh.

Compare ONE incoming fact with the existing memory candidates.

INCOMING FACT:
{fact.model_dump_json()}

EXISTING MEMORY CANDIDATES:
{json.dumps(candidate_data, indent=2)}

CURRENT DATE (AUTHORITATIVE):
{current_date}



CRITICAL CANDIDATE COMPARISON RULES:

1. Evaluate ALL supplied candidate memories before choosing an action.

2. Prioritize candidates matching the incoming fact's context.
   A candidate with the same subject but a different context
   must not override a candidate with the same subject and context.

3. If an existing memory has the same subject, predicate meaning,
   object, and context, but expresses the opposite assertion
   (for example, "uses" versus "does not use"), treat it as
   a direct contradiction candidate.

4. If a direct contradiction exists in the same context and
   overlapping time period, do NOT choose COEXIST merely because
   another candidate has a different context.

5. COEXIST is appropriate when the facts can both be true because
   their contexts, time periods, scopes, or conditions differ.

6. When multiple candidates are relevant, select the candidate
   that provides the strongest direct comparison. Do not select
   an unrelated candidate merely to justify COEXIST.

7. In the explanation, accurately identify the selected candidate
   and compare the actual subject, predicate, object, context,
   and temporal validity. Never claim two predicates are identical
   when they are different.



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



CURRENT DATE (AUTHORITATIVE):
{current_date}

TEMPORAL REASONING RULES:

1. Treat the supplied current date as the authoritative
   reference date. Never guess today's date.

2. A valid_from date earlier than the current date is
   in the past, not the future.

3. A valid_from date equal to the current date means
   the fact becomes valid today.

4. A valid_from date later than the current date means
   the fact is scheduled for the future.

5. A memory with valid_from in the past and valid_until
   absent is currently temporally valid, assuming its
   status is current.

6. Do not use a future deployment or planned change to
   justify coexistence when the supplied dates show that
   both facts apply to the same time period.

7. Before selecting COEXIST, establish a concrete
   difference in context, time period, scope, or conditions.


Do not choose REPLACE merely because two values differ.
Check subject, predicate, context, and temporal meaning.

If uncertain, do not recommend a destructive change.
Prefer COEXIST when both facts may be valid, or REJECT
when the incoming information is unusable.

Rules:

-- Select a target_memory_id from the candidates for
  REPLACE, MODIFY, and COEXIST.
- For COEXIST, select the existing candidate that is
  contextually related to the incoming fact.
- Never return null target_memory_id for COEXIST.
- REJECT may have no target.
- Explain your reasoning.
- Do not invent dates or evidence.
- If two facts have the same subject, attribute and context, and their validity periods overlap, contradictory values cannot be classified as COEXIST merely because one has a valid_from date.
- A date in the past must never be described as future.
- COEXIST requires a defensible difference in context, time period or scope.


IMPORTANT OUTPUT FORMAT:

Return a JSON object containing exactly one top-level field named
"decisions".

The value of "decisions" must be a list containing exactly one
decision object.

Each decision object must contain these fields:

- action: The selected operation (REPLACE, MODIFY, COEXIST, or REJECT).
- target_memory_id: The selected candidate memory ID, or null when no target applies.
- reason: A clear explanation of the decision.
- relationship: The applicable relationship type, or null when not applicable.

Do not use "decision" as the top-level field name.
The top-level field must be "decisions" (plural).
Do not return multiple decisions.


Requirements:
- The top-level key MUST be "decisions" (plural).
- "decisions" MUST contain a list with exactly one decision.
- Use "action" for the operation name.
- Never use "decision" as the top-level key.
- Follow the required Pydantic schema.
"""

    # ----------------------------------
    # STEP 5: LLM DECISION ANALYSIS
    # ----------------------------------

    analysis = generate_structured_response(
        prompt=prompt,
        schema=DecisionAnalysis,
        task_name="memory decision analysis"
    )

    # ----------------------------------
    # STEP 6: VALIDATE DECISION COUNT
    # ----------------------------------

    if len(analysis.decisions) != 1:
        raise ValueError("Expected exactly one decision.")

    decision = analysis.decisions[0]

    # ----------------------------------
    # STEP 7: VALIDATE TARGET MEMORY
    # ----------------------------------

    if decision.action in {"REPLACE", "MODIFY", "COEXIST"}:

        candidate_ids = {
            memory["memory_id"] for memory in candidates
        }

        if decision.target_memory_id not in candidate_ids:
            raise ValueError(
                "The LLM selected a target outside the candidate memories."
            )

    return decision.model_dump()
