"""Connect Haystack directly to The Face Report keyless Streamable HTTP MCP server
(https://thefacereport.com/api/mcp) via mcp-haystack. No account or API key required.
"""

from haystack_integrations.tools.mcp import MCPToolset, StreamableHttpServerInfo


def main() -> None:
    server = StreamableHttpServerInfo(url="https://thefacereport.com/api/mcp")
    toolset = MCPToolset(
        server_info=server,
        tool_names=[
            "find_face_shape",
            "styles_for_face_shape",
            "face_shape_statistics",
        ],
        eager_connect=True,
    )
    try:
        print("Loaded MCP tools:", [t.name for t in toolset.tools])

        styles_tool = next(t for t in toolset.tools if t.name == "styles_for_face_shape")
        styles_res = styles_tool.invoke(face_shape="oval", include=["glasses"])
        print("styles_for_face_shape(oval, glasses) =>", str(styles_res)[:280])

        stats_tool = next(t for t in toolset.tools if t.name == "face_shape_statistics")
        stats_res = stats_tool.invoke(face_shape="diamond")
        print("face_shape_statistics(diamond) =>", str(stats_res)[:280])
    finally:
        toolset.close()


if __name__ == "__main__":
    main()
