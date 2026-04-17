TOOL_USE_STAGE_PROMPT = """<plan>{plan}</plan>
<action>{action}</action>
<verify>{verify}</verify>
<reflection>{reflection}</reflection>
"""


TOOL_USE_MEMORY_PROMPT = """<memory query>{query}</memory query>
<memory result>{result}</memory result>
"""


def render_tool_use_stage(
    plan: str,
    action: str,
    verify: str,
    reflection: str,
) -> str:
    return TOOL_USE_STAGE_PROMPT.format(
        plan=plan,
        action=action,
        verify=verify,
        reflection=reflection,
    )


def render_tool_use_memory(query: str, result: str) -> str:
    return TOOL_USE_MEMORY_PROMPT.format(query=query, result=result)


def tool_use_prompt_bundle(plan: str, action: str, verify: str, reflection: str, query: str, result: str) -> str:
    return "\n".join(
        [
            render_tool_use_stage(plan, action, verify, reflection),
            render_tool_use_memory(query, result),
        ]
    )
