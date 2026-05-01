import operator
from typing import Annotated, List, TypedDict

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_litellm import ChatLiteLLM
from pydantic import BaseModel, Field

load_dotenv()


class AgentState(TypedDict):
    task: str
    plan: List[str]
    context: Annotated[List[str], operator.add]
    feedback: str
    final_report: str
    is_complete: bool


class CriticOutput(BaseModel):
    is_complete: bool = Field(
        description="True if the context contains specific startups, funding rounds, and moats. False if the data is generic fluff or blocked by firewalls."
    )
    feedback: str = Field(
        description="If is_complete is False, provide a ruthless, specific instructions to the Planner on what to search for next and reason for why it is false. If True, then write 'Proceed to final report.'."
    )


def critic_node(state: AgentState):
    print("--- NODE: CRITIC ACTIVATED ---")

    # we want a deterministic output here so we set temperature to 0.0
    # Primary LLM (Anthropic), Secondary LLM (OpenAI)
    primary_llm = ChatLiteLLM(model="claude-haiku-4-5-20251001", temperature=0)
    fallback_llm = ChatLiteLLM(model="gpt-4o-mini", temperature=0)
    robust_llm = primary_llm.with_fallbacks([fallback_llm])

    # Force the LLM to reply strictly according to the Pydantic schema
    structured_llm = robust_llm.with_structured_output(CriticOutput)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a ruthless venture captial partner evaluating a junior analyst's research on the given topic. "
                "Your job is to read the gathered context and determine if it provides enough information given the user provided industry or market or topic to research. "
                "PASS CRITERIA (is_complete = True): "
                "The context MUST contain at least 4 distinct startups (but more is always encouraged) in the target niche, including estimated funding stages or specfic competitive moats. "
                "FAIL CRITERIA (is_complete = False): "
                "The context is generic fluff, SEO garbage, or if the web scrapper is blocked by firewalls (e.g., missing raw content with no startup names), you must fail it. "
                "CRITICAL EXCEPTION: Private market fianical metrics are highly secretive. If you have 4 startups and their strategic moats, but exact revenue numbers are missing, that is acceptable. Pass it. "
                "If you fail the data, write explicit feedback telling the Planner which search strategies failed and what specific keywords or alternative sites to try next. "
                "If the data heavily focuses on publicly traded mega-caps (like Microsoft, Google, Meta, etc.) instead of private startups, reject it and instruct the Planner to use negative search operators.",
            ),
            ("user", "Original Topic:{task}\n\nGathered Context: {context}"),
        ]
    )

    critic_chain = prompt | structured_llm

    print("Evaluating scraped data against the topic...")

    result: CriticOutput = critic_chain.invoke(
        {"task": state["task"], "context": state["context"]}
    )

    print(f"Evaluation result: {result.is_complete}")
    print(f"Feedback: {result.feedback}\n")

    return {"is_complete": result.is_complete, "feedback": result.feedback}


if __name__ == "__main__":
    test_state = {
        "task": "AI Supply Chain Logistics",
        "plan": [],
        "context": [
            "Source: https://www.cbinsights.com/...\nTitle: Market Map: 85+ Startups\nContent: Insights that live where you work. Subscribe to see more.\nRAW_TEXT_SNIPPET: [!] Deep scrape blocked by site firewall.\n---"
        ],
        "feedback": "",
        "final_report": "",
        "is_complete": False,
    }

    new_state = critic_node(test_state)
