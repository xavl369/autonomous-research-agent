"""The four custom tools, and the in-process MCP server that carries them.

In-process means no subprocess and no IPC: the handlers run inside this Python process and
can share module state (the cached Tavily client, the active workspace) directly.

Each tool is declared with a **raw JSON Schema dict** rather than the SDK's shorthand
``{"param": type}`` form. That is required, not stylistic: the shorthand marks every key
required, so optional parameters are only expressible through a full schema with an
explicit ``required`` list.
"""

from claude_agent_sdk import create_sdk_mcp_server

from .downloads import download_pdfs
from .extract import web_extract
from .reports import save_report
from .search import web_search

RESEARCH_TOOLS = create_sdk_mcp_server(
    name="research",
    version="2.0.0",
    tools=[web_search, web_extract, download_pdfs, save_report],
)

#: Everything the lead agent may call. SDK MCP tools are addressed as
#: ``mcp__<server>__<tool>``, so renaming the server or a tool means changing these too --
#: otherwise the tool is silently not permitted rather than failing loudly.
TOOL_NAMES = [
    "mcp__research__web_search",
    "mcp__research__web_extract",
    "mcp__research__download_pdfs",
    "mcp__research__save_report",
]

#: What a sub-researcher may call. It gathers evidence and hands it back in a message, so
#: it deliberately cannot write files: ``save_report`` stays with the lead, leaving exactly
#: one writer of the deliverable.
TOOL_NAMES_SUBRESEARCHER = [
    "mcp__research__web_search",
    "mcp__research__web_extract",
    "mcp__research__download_pdfs",
]

__all__ = [
    "RESEARCH_TOOLS",
    "TOOL_NAMES",
    "TOOL_NAMES_SUBRESEARCHER",
    "download_pdfs",
    "save_report",
    "web_extract",
    "web_search",
]
