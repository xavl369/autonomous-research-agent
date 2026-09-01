"""The save_report tool: the agent's only way to produce a deliverable.

The built-in Write tool is disabled, so this is the single channel through which anything
reaches the user -- which is also what makes completion objectively checkable.
"""

import re
from pathlib import Path

from claude_agent_sdk import tool

from ..workspace import active_workspace

def _safe_report_name(filename: str) -> str:
    """Reduce any model-supplied filename to a safe basename inside REPORTS_DIR.

    The model chooses this string, so it is untrusted input: strip every directory
    component (``../``, absolute paths, drive letters) before it reaches the filesystem.
    """
    # Normalise separators first -- on POSIX, Path("C:\\x\\y.md").name is the whole string.
    name = Path(str(filename).replace("\\", "/")).name
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-._")
    if not name:
        name = "report.md"
    if not name.lower().endswith((".md", ".markdown", ".txt")):
        name += ".md"
    return name[:120]


@tool(
    "save_report",
    "Write the research deliverable to the local ./reports folder. This is the only way to "
    "deliver a report -- text written in conversation is not saved anywhere. Use exactly the "
    "filename given in the brief. Use mode 'append' to checkpoint findings during a long "
    "run, and 'overwrite' for the finished report.",
    {
        "type": "object",
        "properties": {
            "filename": {
                "type": "string",
                "description": "Report filename, e.g. 'my-topic-20260813.md'. Basename only; "
                "any directory part is stripped.",
            },
            "content": {"type": "string", "description": "Markdown content to write."},
            "mode": {
                "type": "string",
                "enum": ["overwrite", "append"],
                "description": "Default 'overwrite'.",
            },
        },
        "required": ["filename", "content"],
    },
)
async def save_report(args: dict) -> dict:
    content = args.get("content") or ""
    if not content.strip():
        return {
            "content": [{"type": "text", "text": "Refusing to write an empty report."}],
            "is_error": True,
        }

    report_dir = active_workspace().reports_dir
    report_dir.mkdir(parents=True, exist_ok=True)
    destination = report_dir / _safe_report_name(args["filename"])
    mode = (args.get("mode") or "overwrite").lower()

    if mode == "append" and destination.exists():
        existing = destination.read_text(encoding="utf-8")
        destination.write_text(existing + "\n" + content, encoding="utf-8")
    else:
        destination.write_text(content, encoding="utf-8")

    size = len(destination.read_text(encoding="utf-8"))
    return {
        "content": [
            {
                "type": "text",
                "text": f"Wrote {destination.name} ({mode}); the file now holds "
                f"{size} characters at {destination}.",
            }
        ]
    }


# In-process MCP server: the tools run inside this Python process (no subprocess, no IPC),
