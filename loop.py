import time
from google import genai
from google.genai import types
from config import MAX_STEPS, MODEL_NAME
from memory import save_note, get_notes, record_progress

# ─── Agentic loop ─────────────────────────────────────────────────────────────

CUSTOM_TOOLS = [save_note, get_notes, record_progress]
TOOLS_MAP    = {fn.__name__: fn for fn in CUSTOM_TOOLS}

BUILTIN_TOOLS = [
    types.Tool(google_search=types.GoogleSearch()),
    types.Tool(url_context=types.UrlContext()),
    # NOTE: code_execution cannot be combined with custom function calling —
    # the Gemini API rejects requests that mix the two. Omitted intentionally.
]

# Retriable HTTP status codes / error substrings
_RETRIABLE = ("429", "500", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "ServiceUnavailable")


def _is_retriable_error(exc: Exception) -> bool:
    msg = str(exc)
    return any(code in msg for code in _RETRIABLE)


def agentic_loop(
    client:  genai.Client,
    history: list,
    config:  types.GenerateContentConfig,
    verbose: bool = True,
) -> str:
    """
    Manual agentic loop — runs until Gemini returns a plain text response.
    Handles client-side custom tool calls; built-in tools run server-side automatically.
    Retries up to 3 times with exponential backoff on 429/500/503 errors.
    """
    step = 0

    while step < MAX_STEPS:
        step += 1

        # Retry loop — exponential backoff on transient API errors
        response = None
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model=MODEL_NAME,
                    contents=history,
                    config=config,
                )
                break
            except Exception as e:
                if attempt < 2 and _is_retriable_error(e):
                    wait = 2 ** attempt
                    if verbose:
                        print(f"  [API error, retrying in {wait}s: {str(e)[:80]}]")
                    time.sleep(wait)
                else:
                    raise

        if not response.candidates:
            reason = getattr(response, "prompt_feedback", "unknown reason")
            return f"No response from model ({reason}). Try rephrasing."

        model_turn = response.candidates[0].content
        history.append(model_turn)

        fn_calls = [p.function_call for p in model_turn.parts if p.function_call is not None]

        # No custom tool calls — model has produced its final text answer
        if not fn_calls:
            return response.text or ""

        if verbose:
            print(f"\n  Step {step}: {len(fn_calls)} tool call(s)")

        result_parts = []
        for fc in fn_calls:
            args = dict(fc.args)
            fn   = TOOLS_MAP.get(fc.name)

            if verbose:
                args_str = ", ".join(f"{k}={repr(v)[:50]}" for k, v in args.items())
                print(f"    {fc.name}({args_str})")

            result = fn(**args) if fn else f"Unknown tool: {fc.name}"

            if verbose:
                preview = str(result).replace("\n", " ")[:100]
                print(f"    -> {preview}{'...' if len(str(result)) > 100 else ''}")

            result_parts.append(
                types.Part(
                    function_response=types.FunctionResponse(
                        name=fc.name,
                        response={"result": result},
                    )
                )
            )

        history.append(types.Content(role="user", parts=result_parts))

    return "Reached max steps — the agent may be stuck. Try 'clear' and ask again."
