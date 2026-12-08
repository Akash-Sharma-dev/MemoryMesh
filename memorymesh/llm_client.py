
import os
from google import genai
from google.genai import types
from groq import Groq


def is_temporary_error(error):
    """
    Return True only for errors that may be temporary.
    Do not hide authentication or invalid-request errors.
    """

    status = (
        getattr(error, "status_code", None)
        or getattr(error, "code", None)
    )

    if status in {408, 429, 500, 502, 503, 504}:
        return True

    message = str(error).casefold()

    temporary_terms = (
        "overloaded",
        "resource exhausted",
        "rate limit",
        "too many requests",
        "service unavailable",
        "temporarily unavailable",
        "internal server error",
        "deadline exceeded",
        "timed out",
        "timeout",
        "connection error",
    )

    return any(term in message for term in temporary_terms)


def generate_structured_response(prompt, schema, task_name):
    """
    Generate a Pydantic-validated response.

    Primary: Gemini
    Fallback: Groq, only on temporary Gemini failures.

    If Gemini credentials are absent, try Groq directly.
    """

    gemini_key = os.getenv("GEMINI_API_KEY")
    gemini_model = os.getenv(
        "LLM_MODEL",
        "gemini-3.5-flash-lite"
    )

    groq_key = os.getenv("GROQ_API_KEY")
    groq_model = os.getenv(
        "GROQ_MODEL",
        "openai/gpt-oss-20b"
    )

    response_text = None
    gemini_error = None

    # ----------------------------------
    # PRIMARY: GEMINI
    # ----------------------------------

    if gemini_key:

        try:
            client = genai.Client(api_key=gemini_key)

            response = client.models.generate_content(
                model=gemini_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema,
                    temperature=0
                )
            )

            response_text = response.text

            if not response_text:
                raise ValueError(
                    f"Gemini returned an empty response for {task_name}."
                )

        except Exception as error:

            if not is_temporary_error(error):
                raise

            gemini_error = error

    else:
        gemini_error = ValueError(
            "GEMINI_API_KEY is missing."
        )

    # ----------------------------------
    # FALLBACK: GROQ
    # ----------------------------------

    if response_text is None:

        if not groq_key:
            raise RuntimeError(
                f"Gemini failed for {task_name}, and GROQ_API_KEY "
                f"is missing. Gemini error: {gemini_error}"
            ) from gemini_error

        try:
            client = Groq(
                api_key=groq_key,
                timeout=30.0
            )

            response = client.chat.completions.create(
                model=groq_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Follow the user's instructions exactly. "
                            "Return only a valid JSON object matching "
                            "the required response structure."
                        )
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                response_format={
                    "type": "json_object"
                },
                temperature=0
            )

            response_text = response.choices[0].message.content

            if not response_text:
                raise ValueError(
                    f"Groq returned an empty response for {task_name}."
                )

        except Exception as groq_error:
            raise RuntimeError(
                f"Both LLM providers failed for {task_name}. "
                f"Gemini error: {gemini_error}. "
                f"Groq error: {groq_error}"
            ) from groq_error

    # ----------------------------------
    # VALIDATE STRUCTURED OUTPUT
    # ----------------------------------

    try:
        return schema.model_validate_json(response_text)

    except Exception as error:
        raise ValueError(
            f"Invalid structured response for {task_name}: {error}"
        ) from error
