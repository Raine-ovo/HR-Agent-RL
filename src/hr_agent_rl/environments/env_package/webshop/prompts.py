WEBSHOP_STAGE_PROMPT = """<plan>{plan}</plan>
<action>{action}</action>
<verify>{verify}</verify>
<reflection>{reflection}</reflection>
"""


WEBSHOP_RESULT_PROMPT = """<search results>{results}</search results>
<selected item>{selected}</selected item>
"""


def render_webshop_stage(
    plan: str,
    action: str,
    verify: str,
    reflection: str,
) -> str:
    return WEBSHOP_STAGE_PROMPT.format(
        plan=plan,
        action=action,
        verify=verify,
        reflection=reflection,
    )


def render_webshop_result(results: str, selected: str) -> str:
    return WEBSHOP_RESULT_PROMPT.format(results=results, selected=selected)


def webshop_prompt_bundle(
    plan: str,
    action: str,
    verify: str,
    reflection: str,
    results: str,
    selected: str,
) -> str:
    return "\n".join(
        [
            render_webshop_stage(plan, action, verify, reflection),
            render_webshop_result(results, selected),
        ]
    )
