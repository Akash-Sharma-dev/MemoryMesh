import os

from google import genai
from google.genai import types

from memorymesh.schemas import ExtractionResult


def extract_facts(statement: str) -> ExtractionResult:

    api_key = os.getenv("GEMINI_API_KEY")
    model = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")

    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing from .env")

    client = genai.Client(api_key=api_key)

    prompt = f"""
You are an information extraction component for MemoryMesh.

Your task is to extract atomic, independently meaningful facts from the user's statement.

RULES:

1. Extract only information explicitly supported by the user's statement.

2. Do not invent missing dates, entities, values, relationships, or context.

3. Split a statement into multiple atomic facts only when it contains multiple independently meaningful pieces of information.

4. Keep the subject, predicate, and object clear and concise.

5. Include context when it is explicitly available in the statement.

6. Use YYYY-MM-DD for dates when the date is unambiguous.

7. If the date is incomplete or ambiguous, use null.

8. Do not make memory decisions. Only extract facts.

9. HANDLE REPLACEMENT AND CONTRAST LANGUAGE CAREFULLY:

   When a statement expresses that a new value replaces an old value, extract the new positive fact.

   For example:
   "The production server uses Python 3.12 instead of Python 3.10."

   Extract:
   - production server — uses — Python 3.12

   Do NOT additionally extract:
   - production server — does not use — Python 3.10

   The old value is already represented by the existing memory and will be handled by the memory decision engine.

10. Do not convert implied negations, contrasts, or replacement language into additional facts.

11. Explicitly stated negative facts may be extracted when they represent independently meaningful information rather than merely restating the old value in a replacement statement.

12. Preserve explicitly stated temporal information. If a change date is provided, assign it to valid_from for the relevant fact.

13. Never generate duplicate or redundant facts from the same statement.

14. If a statement contains uncertainty or insufficient information, do not turn assumptions into definite facts.

Return only the extracted facts using the expected structured output format.

User statement:
{statement}
"""

    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ExtractionResult,
            temperature=0
        )
    )

    if not response.text:
        raise ValueError("Gemini returned an empty response")

    return ExtractionResult.model_validate_json(response.text)