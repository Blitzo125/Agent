"""Auto-discovers all skill files in this folder.

Convention: each .py file (except __init__.py) must define:
    name: str                          — skill identifier
    build_prompt(**kwargs) -> str       — returns the task prompt

To add a new skill, create skills/my_skill.py:

    name = "my_skill"

    def build_prompt(**kwargs) -> str:
        return "Do something useful."
"""

import importlib
import pkgutil
import pathlib

_pkg_path = str(pathlib.Path(__file__).parent)

SKILLS: dict[str, object] = {}

for finder, module_name, is_pkg in pkgutil.iter_modules([_pkg_path]):
    mod = importlib.import_module(f"{__name__}.{module_name}")
    skill_name  = getattr(mod, "name", None)
    skill_build = getattr(mod, "build_prompt", None)
    if skill_name and callable(skill_build):
        SKILLS[skill_name] = mod
