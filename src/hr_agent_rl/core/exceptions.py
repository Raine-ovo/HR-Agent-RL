class HRAgentRLError(Exception):
    """Base exception for HR-Agent-RL."""


class ConfigValidationError(HRAgentRLError):
    """Raised when a config file is invalid."""


class DatasetError(HRAgentRLError):
    """Raised when a dataset file is malformed."""


class RolloutExecutionError(HRAgentRLError):
    """Raised when rollout execution fails."""


class ToolExecutionError(HRAgentRLError):
    """Raised when a tool call cannot be completed."""


class TrainingError(HRAgentRLError):
    """Raised when training aggregation or export fails."""


def format_exception_context(error_type: str, message: str, **context) -> str:
    if not context:
        return f"{error_type}: {message}"
    rendered = ", ".join(f"{key}={value}" for key, value in sorted(context.items()))
    return f"{error_type}: {message} ({rendered})"


def exception_payload(error_type: str, message: str, **context) -> dict[str, object]:
    return {
        "error_type": error_type,
        "message": message,
        "context": context,
        "formatted": format_exception_context(error_type, message, **context),
    }
