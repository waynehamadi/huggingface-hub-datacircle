"""Tools for huggingface_hub's InferenceClient on Datacircle's open API (https://api.datacircle.dev/v1): find the best GTM APIs, no key."""

from huggingface_hub_datacircle._api import BASE_URL, DatacircleError
from huggingface_hub_datacircle.tools import (
    TOOL_NAMES,
    acall,
    acall_all,
    call,
    call_all,
    collect_tool_calls,
    datacircle_tools,
    run,
)

__version__ = "0.1.0"
__all__ = ["BASE_URL", "DatacircleError", "TOOL_NAMES", "acall", "acall_all", "call", "call_all", "collect_tool_calls",
           "datacircle_tools", "run"]
