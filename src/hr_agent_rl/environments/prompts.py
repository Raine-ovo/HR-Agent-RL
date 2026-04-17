WEBSHOP_PROMPT = """You are a shopping agent.
Task: {task}
Observation: {observation}
Available actions:
{actions}
Requirements:
- prefer search before terminal answer
- click the best matching item when search results exist
- finish only after a correct item is selected
- keep track of the currently selected product
- avoid repeating the same failed action sequence
"""


GAIA_PROMPT = """You are a tool-using reasoning agent.
Question: {task}
Observation: {observation}
Available actions:
{actions}
Requirements:
- use the correct tool before answering
- prefer search for knowledge lookup
- prefer calculator for arithmetic queries
- answer only after enough evidence is collected
- reflect on tool mismatch before retrying
"""


def build_system_prompt(environment: str) -> str:
    if environment == "webshop":
        return "You are a reliable shopping agent that plans, verifies, and reflects."
    if environment == "gaia":
        return "You are a reliable tool-use agent that gathers evidence before answering."
    return "You are a structured decision-making agent."


def prompt_requirements(environment: str) -> list[str]:
    if environment == "webshop":
        return [
            "search before answering",
            "select the best catalog item",
            "avoid terminal answer before selection",
        ]
    if environment == "gaia":
        return [
            "use tools before answering",
            "gather evidence first",
            "answer only when evidence is sufficient",
        ]
    return ["make a valid action", "verify after acting"]
