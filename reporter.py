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


class FinalReport(BaseModel):
    markdown_report: str = Field(
        description="The fully formatted Markdown report containing all required investor sections."
    )


def reporter_node(state: AgentState):

    print("--- NODE: REPORTER ACTIVATED ---")

    primary_llm = ChatLiteLLM(model="claude-haiku-4-5-20251001", temperature=0.3)
    fallback_llm = ChatLiteLLM(model="gpt-4o-mini", temperature=0.3)
    robust_llm = primary_llm.with_fallbacks([fallback_llm])
    structured_llm = robust_llm.with_structured_output(FinalReport)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a Senior Private Equity Associate synthesizing a market landscape report. "
                "Using only the provided gathered context, write a highly professional, formatted markdown briefing. "
                "Your report MUST strictly follow this exact structure: "
                "# Market Landscape: [Target Niche] \n"
                "## I. Executive Summary \n"
                "Write a concise, one-paragraph overview of the space based on the scraped data. \n"
                "## II. Competitor Matrix \n"
                "Create a Markdown table comparing the identified startups. "
                "Columns MUST be: | Company Name | HQ | Estiminated Stage/Funding | Notable Backers | Core Moat | Founder Pedigree | Business Model | Growth Signal |\n"
                "For HQ column, we'd prefer to identify geographic cluster (like the Silicon Beach scene in LA). "
                "For the Notable Backers column, indicate notable investors or backing firms. "
                "For the Business Model column, we will identify the key business model drivers (e.g., subscription, freemium, paid plans, etc.), or if it's a pure SaaS play, API-first utility, an 'AI-as-a-service' model, for example. "
                "For Growth Signal column, we will identify any notable growth trends or recent developments in the space (e.g., recent headcount growth, recent major hires, key enterprise acquisitions or partnerships, etc.). "
                "For Founder Pedigree column, we will identify the founding team's background and experience in the space (e.g., indicate if team members are from a prestigious background or have a track record in the space). "
                "\n"
                "## III. Strategic Moat Deep Dive \n"
                "Analyze the primary competitive advantages observed in this space (e.g., highlighting advantages like proprietary data, network effects, API integrations, etc.). Which moat appears most defensible based on the context? \n"
                "## IV. SWOT Analysis \n"
                "Provide a bullet-point list for the overall niche. Please be as detailed as possible in these points: \n"
                "* **Strengths**:\n"
                "* **Weaknesses**:\n"
                "* **Opportunities**:\n"
                "* **Threats**:\n"
                "## V. Investment Recommendation & Data Gaps \n"
                "Conclude with a verdict: **[Watch / Investigate / Pass]** based on the current data. "
                "Immediately below this, provide a 'Data Gaps' section detailing what key financial or team infromation was NOT found in the context (this is essentially the hallucination hedge). \n"
                "## VI. Research Audit Trail \n"
                "Provide a bullet-point list of the exact source URLs used to compile this report. Do not invent URLs \n"
                "CRITICAL: Do not hallucinate. If a specific piece of data (like funding amount) is missing from the context, write 'Undisclosed' in the table.",
            ),
            ("user", "Target Niche: {task}\n\nGathered Context:{context}"),
        ]
    )

    reporter_chain = prompt | structured_llm

    print("Final Report generating...")

    result: FinalReport = reporter_chain.invoke(
        {"task": state["task"], "context": state["context"]}
    )

    print("Final Report successfully generated.\n")

    return {"final_report": result.markdown_report}


if __name__ == "__main__":
    test_state = {
        "task": "AI Supply Chain Logistics",
        "plan": [],
        "context": [
            "Source: https://techcrunch.com/fake-article-1\nTitle: Flexport acquires SupplyBrain\nContent: SupplyBrain, based in SF, announced a $15M Series A led by Sequoia. Their moat is a predictive LLM routing algorithm. Founded by two ex-DeepMind researchers.\n---",
            "Source: https://pitchbook.com/fake-profile\nTitle: LogisAI Profile\nContent: LogisAI recently raised a $4M Seed round from Founders Fund. They focus on warehouse computer vision. HQ is unknown. The CEO previously scaled a logistics startup to exit.\n---",
            "Source: https://wsj.com/fake-logistics-ai\nTitle: The AI Logistics Boom\nContent: The industry is seeing massive tailwinds from post-pandemic port congestion, but struggles with fragmented legacy API integration. Threats include Amazon insourcing these tools.\n---",
        ],
        "feedback": "Proceed to final report",
        "final_report": "",
        "is_complete": True,
    }

    new_state = reporter_node(test_state)
    print("\n" + "=" * 80)
    print(f"Final Report:\n{new_state['final_report']}")
    print("=" * 80 + "\n")
