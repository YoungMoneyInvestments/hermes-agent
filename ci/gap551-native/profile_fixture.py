"""Create and examine only the disposable Bots acceptance profiles."""
import json
import os
from pathlib import Path
import sys

from hermes_yaml import safe_load

HOME = Path(os.environ["HERMES_HOME"]).resolve()
SUN = "Example-Skill"
SKILL = "example-skill"
BODY = "GAP-551 synthetic full-view sentinel"
LOCAL_MODEL = """model:
  provider: mock
  default: mock-model
providers:
  mock:
    api: http://127.0.0.1:9/v1
    name: Mock
    api_mode: chat_completions
    key_env: MOCK_API_KEY
    models:
      mock-model: {}
auxiliary:
  title_generation:
    enabled: false
security:
  tirith_enabled: false
"""

command = sys.argv[1]
if command == "seed":
    HOME.mkdir(parents=True, exist_ok=True)
    (HOME / "config.yaml").write_text(LOCAL_MODEL, encoding="utf-8")
    for profile, disabled in (("alpha", f"[{SUN}]"), ("beta", "[]")):
        profile_home = HOME / "profiles" / profile
        skill_path = profile_home / "skills" / SKILL / "SKILL.md"
        skill_path.parent.mkdir(parents=True)
        skill_path.write_text(
            f"---\nname: {SKILL}\ndescription: Synthetic Bots acceptance\n---\n# Example skill\n\n{BODY}\n",
            encoding="utf-8",
        )
        (profile_home / "config.yaml").write_text(
            f"{LOCAL_MODEL}skills:\n  disabled: {disabled}\n", encoding="utf-8"
        )
elif command == "observe":
    name = sys.argv[2]
    if name not in {"alpha", "beta"}:
        raise ValueError("unknown synthetic profile")
    profile_home = HOME / "profiles" / name
    os.environ["HERMES_HOME"] = str(profile_home)
    from tools.skills_tool import _find_all_skills, skill_view

    config = safe_load((profile_home / "config.yaml").read_text(encoding="utf-8"))
    view = json.loads(skill_view(SKILL, preprocess=False))
    print(json.dumps({
        "disabled": config.get("skills", {}).get("disabled", []),
        "discovered": any(item["name"] == SKILL for item in _find_all_skills()),
        "fullView": bool(view["success"] and BODY in json.dumps(view)),
        "disabledRefusal": bool(not view["success"] and "is disabled" in view["error"]),
    }))
else:
    raise ValueError("unknown fixture operation")
