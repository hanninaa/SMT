import argparse
import json

from toolkit.measurement_toolbox_mcp import MeasurementToolboxMCP


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Measurement Toolbox MCP runner")
    parser.add_argument("--work-dir", default="./toolbox_mcp_workspace", help="Workspace for intermediate artifacts")
    parser.add_argument("--list-tools", action="store_true", help="List all toolbox tools and schemas")
    parser.add_argument("--tool", default="", help="Tool name to invoke")
    parser.add_argument("--args-json", default="{}", help="Tool arguments in JSON string")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    toolbox = MeasurementToolboxMCP(work_dir=args.work_dir)

    if args.list_tools:
        print(json.dumps(toolbox.list_tools(), ensure_ascii=False, indent=2))
        return

    if args.tool:
        tool_args = json.loads(args.args_json)
        result = toolbox.invoke(args.tool, tool_args)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    print("No action requested. Use --list-tools or --tool with --args-json.")


if __name__ == "__main__":
    main()
