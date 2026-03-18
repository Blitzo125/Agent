"""Auto-discovers all tool files in this folder.

Convention: each .py file (except __init__.py) must define a `tool` variable
pointing to a callable. That callable becomes a custom tool available to
the Gemini agent.

To add a new tool, create a file like tools/my_tool.py:

    def my_tool(arg: str) -> str:
        \"\"\"Docstring becomes the tool description for Gemini.\"\"\"
        return "result"

    tool = my_tool
"""

import importlib
import pkgutil
import pathlib

_pkg_path = str(pathlib.Path(__file__).parent)

CUSTOM_TOOLS: list = []
TOOLS_MAP: dict[str, callable] = {}

for finder, module_name, is_pkg in pkgutil.iter_modules([_pkg_path]):
    mod = importlib.import_module(f"{__name__}.{module_name}")
    fn = getattr(mod, "tool", None)
    if callable(fn):
        CUSTOM_TOOLS.append(fn)
        TOOLS_MAP[fn.__name__] = fn
