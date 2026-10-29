import json
import os
from typing import Any

from qwen_agent.tools import TOOL_REGISTRY
from qwen_agent.tools.base import BaseTool, register_tool


try:
    from zai import ZhipuAiClient
except Exception:
    ZhipuAiClient = None


@register_tool("Online Search")
class OnlineSearchTool(BaseTool):
    description = "Online medical retrieval/verification tool via Zhipu web search."
    parameters = {
        "type": "object",
        "properties": {
            "api_key": {"type": "string"},
            "search_query": {"type": "string"},
            "measurement_mm": {"type": "number"},
            "disease": {"type": "string"},
            "count_per_query": {"type": "integer"},
            "search_engine": {"type": "string"},
            "search_recency_filter": {"type": "string"},
            "content_size": {"type": "string"},
            "layered_query": {"type": "boolean"},
        },
        "required": [],
    }

    @staticmethod
    def _response_to_payload(response: Any) -> Any:
        if hasattr(response, "model_dump"):
            return response.model_dump()
        if hasattr(response, "model_dump_json"):
            return json.loads(response.model_dump_json())
        return str(response)

    @staticmethod
    def _build_base_topic(args: dict[str, Any]) -> str:
        search_query = args.get("search_query")
        if search_query:
            return str(search_query)

        measurement_mm = args.get("measurement_mm")
        disease = args.get("disease", "lung nodule")
        if measurement_mm is not None:
            return f"{measurement_mm}mm {disease}"
        return f"{disease}"

    @staticmethod
    def _build_layered_queries(base_topic: str) -> dict[str, str]:
        return {
            "guideline": f"{base_topic} guideline recommendations diagnosis follow-up management",
            "risk_studies": f"{base_topic} risk studies cohort outcomes malignancy probability",
            "threshold_stats": f"{base_topic} threshold statistics sensitivity specificity cutoff mm",
        }

    def _run_search(
        self,
        client: Any,
        query: str,
        count: int,
        search_engine: str,
        search_recency_filter: str,
        content_size: str,
    ) -> dict[str, Any]:
        response = client.web_search.web_search(
            search_engine=search_engine,
            search_query=query,
            count=count,
            search_recency_filter=search_recency_filter,
            content_size=content_size,
        )
        return {
            "query": query,
            "count": count,
            "result": self._response_to_payload(response),
        }

    def call(self, params: str, **kwargs: Any) -> str:
        args = self._verify_json_format_args(params)

        if ZhipuAiClient is None:
            return json.dumps(
                {
                    "ok": False,
                    "error": "zai not installed. Please `pip install zhipuai` or package providing ZhipuAiClient.",
                },
                ensure_ascii=False,
            )

        api_key = os.getenv("ZHIPU_API_KEY", "")
        if not api_key:
            return json.dumps({"ok": False, "error": "Missing api_key / ZHIPUAI_API_KEY"}, ensure_ascii=False)

        search_query = args.get("search_query")
        if not search_query:
            measurement_mm = args.get("measurement_mm")
            disease = args.get("disease", "lung nodule")
            if measurement_mm is not None:
                search_query = f"{measurement_mm}mm {disease} clinical significance"
            else:
                search_query = f"{disease} measurement guideline mm"

        count = int(args.get("count_per_query", 2))
        search_engine = args.get("search_engine", "search_pro")
        search_recency_filter = args.get("search_recency_filter", "noLimit")
        content_size = args.get("content_size", "high")
        layered_query = bool(args.get("layered_query", True))

        client = ZhipuAiClient(api_key=api_key)
        if layered_query:
            base_topic = self._build_base_topic(args)
            layered_queries = self._build_layered_queries(base_topic)
            results = {
                layer_name: self._run_search(
                    client=client,
                    query=layer_query,
                    count=count,
                    search_engine=search_engine,
                    search_recency_filter=search_recency_filter,
                    content_size=content_size,
                )
                for layer_name, layer_query in layered_queries.items()
            }
        else:
            results = {
                "single": self._run_search(
                    client=client,
                    query=search_query,
                    count=count,
                    search_engine=search_engine,
                    search_recency_filter=search_recency_filter,
                    content_size=content_size,
                )
            }

        return json.dumps(
            {
                "ok": True,
                "query": search_query,
                "count": count,
                "results": results,
                "result": results,
            },
            ensure_ascii=False,
        )

def register_online_search_tools() -> None:
    TOOL_REGISTRY.pop("Online Search", None)
    register_tool("Online Search")(OnlineSearchTool)
