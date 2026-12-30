"""Model-specific prompts and chat-completion request options."""

QWEN_THINKING_MODELS = (
    "Qwen/Qwen3-VL-8B-Thinking",
    "Qwen/Qwen3-VL-32B-Thinking",
)
QWEN_REASONING_EFFORT_MODELS = ("Qwen/Qwen3.8-27B",)
QWEN_VL_MODELS = (
    "Qwen/Qwen3-VL-32B-Instruct",
    "Qwen/Qwen3-VL-8B-Instruct",
    *QWEN_THINKING_MODELS,
    *QWEN_REASONING_EFFORT_MODELS,
)
DEEPSEEK_V4_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
SUPPORTED_API_MODELS = (*QWEN_VL_MODELS, DEEPSEEK_V4_MODEL)
THINKING_BUDGET_MODELS = (*QWEN_THINKING_MODELS, *QWEN_REASONING_EFFORT_MODELS, DEEPSEEK_V4_MODEL)
DEFAULT_THINKING_BUDGET = 16384


def model_request_options(model, reasoning_effort=None):
    if model in QWEN_VL_MODELS:
        options = {"response_format": {"type": "json_object"}}
        if model in QWEN_REASONING_EFFORT_MODELS and reasoning_effort is not None:
            options["reasoning_effort"] = reasoning_effort
        return options
    if reasoning_effort is not None:
        return {"reasoning_effort": reasoning_effort}
    return {}
