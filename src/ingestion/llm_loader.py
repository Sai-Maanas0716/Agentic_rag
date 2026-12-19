from crewai import LLM

def llm() -> LLM:

    return LLM(
        model="gemini/gemini-3.5-flash-lite"
    )