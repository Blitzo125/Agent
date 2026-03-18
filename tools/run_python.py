"""Tool: execute Python code in a sandboxed subprocess."""

import subprocess
import tempfile
import os

TIMEOUT_SECONDS = 10
_SUBPROCESS_ENV = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}


def run_python(code: str) -> str:
    """Execute Python code and return stdout + stderr.

    Args:
        code: Python source code to execute.

    Returns:
        Combined stdout and stderr output, or error message.
    """
    if not code or not code.strip():
        return "No code provided."

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, dir=tempfile.gettempdir()
        ) as f:
            f.write(code)
            tmp_path = f.name

        result = subprocess.run(
            ["python3", tmp_path],
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
            env=_SUBPROCESS_ENV,
        )

        output = ""
        if result.stdout:
            output += result.stdout
        if result.stderr:
            output += ("\n--- stderr ---\n" if output else "") + result.stderr
        if not output:
            output = "(no output)"
        if result.returncode != 0:
            output += f"\n[exit code: {result.returncode}]"

        return output[:5000]

    except subprocess.TimeoutExpired:
        return f"Code timed out after {TIMEOUT_SECONDS}s."
    except Exception as e:
        return f"Execution error: {e}"
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


tool = run_python
