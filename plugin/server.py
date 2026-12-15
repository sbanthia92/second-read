"""Start the Second Read MCP server over stdio, from the release pinned in uv.lock."""

from secondread.mcp_local.main import main

if __name__ == "__main__":
    main()
