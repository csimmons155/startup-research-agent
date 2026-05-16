import operator
import os
import re
from typing import Annotated, List, TypedDict

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from tavily import TavilyClient

# Load in saved keys from .env file
load_dotenv()
DEBUG = 0


# Define the state blueprint of the workflow (with updated context type)
class AgentState(TypedDict):
    task: str
    plan: List[str]
    context: Annotated[
        List[str], operator.add
    ]  # tells LangChain to append instead of overwrite
    feedback: str
    final_report: str
    is_complete: bool


def executor_node(state: AgentState):
    print("--- NODE: EXECUTOR ACTIVATED ---")

    new_context = []
    plan = state.get("plan", [])
    task = state.get("task", "")
    feedback = state.get("feedback", "")

    # Part 1: Internal memory retrieval (RAG)
    if feedback:
        print(
            "[RAG] Skipping internal database on retry loop. Focusing on new search queries."
        )
    else:
        try:
            print("[RAG] Querying Internal Proprietary Database...")
            embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
            vector_store = Chroma(
                persist_directory="../rag-db/internal_db",
                embedding_function=embeddings,
                collection_metadata={"hnsw:space": "cosine"},
            )

            retriever = vector_store.as_retriever(
                search_type="similarity_score_threshold",
                search_kwargs={"score_threshold": 0.45, "k": 2},
            )

            condensed_query = f"Topic: {task}. Context: {', '.join(plan)}"
            valid_internal_docs = retriever.invoke(condensed_query)

            # --- TEMPORARY DIAGNOSTIC TOOL ---
            # Used to verify the thresholds to use for similarity search
            if DEBUG:
                print(f"\n[DEBUG] Running raw score check for: '{task}'")
                raw_scores = vector_store.similarity_search_with_relevance_scores(
                    condensed_query, k=2
                )
                for doc, score in raw_scores:
                    print(
                        f"[DEBUG] Found {doc.metadata.get('company_name')} | Score: {score:.4f}"
                    )
            # ---------------------------------

            if valid_internal_docs:
                print(f"[RAG] Found {len(valid_internal_docs)} relevant internal docs")
                for doc in valid_internal_docs:
                    formatted_rag = (
                        f"SOURCE: INTERNAL PROPRIETARY DATA ({doc.metadata.get('source', 'Unknown')})\n"
                        f"TITLE: Internal Knowledge Match\n"
                        f"CONTENT: {doc.page_content}\n"
                        f"RAW_TEXT_SNIPPET: N/A\n"
                        f"---\n"
                    )

                    new_context.append(formatted_rag)
            else:
                print(
                    "[RAG] No relevant internal docs found. Relying solely on external search."
                )

        except Exception as e:
            print(f"[RAG] Database connection failed: {e}")

    # Part 2: External search using Tavily API

    # Initate Tavily API (key is automatically detected)
    taily_api_key = os.getenv("TAVILY_API_KEY")
    if not taily_api_key:
        raise ValueError("TAVILY_API_KEY not found in .env")
    else:
        client = TavilyClient(api_key=taily_api_key)
        print(f"[WEB] Executing {len(plan)} Tavily web searches...")

        # Loop over all the search queries to make
        for step in plan:
            print(f"    -> Searching: {step}")
            try:
                # Tavily returns a list of dictionaries and we extract the values from keys: url and content
                # for each search result.
                # The 'advanced' search depth opens multiple links and cross references them and
                # attempts to bypass the bot blockers to find the most relevant results.
                # It just takes a bit long than the 'basic' search depth.
                # Also, the 'include_raw_content' parameter returns the entire raw content of the page.
                response = client.search(
                    query=step,
                    search_depth="advanced",
                    max_results=1,
                    include_raw_content=True,
                )

                results = response.get("results", [])

                for result in results:
                    raw_text = result.get("content", "No content provided.")

                    # regex: \s+ looks for any amount of whitespace (e.g. newlines, tabs, multiple spaces)
                    # and just replaces it with a single space.
                    clean_text = re.sub(r"\s+", " ", raw_text).strip()

                    # Get entire raw content (uncleaned)
                    raw_data = result.get("raw_content")
                    if raw_data:
                        raw_snippet = str(raw_data)[:1000] + "... [TRUNCATED]"
                    else:
                        raw_snippet = "[!] Deep scrape blocked by site firewall. Relying on surface content."

                    formatted_result = (
                        f"SOURCE: {result.get('url', 'Unknown URL')}\n"
                        f"TITLE: {result.get('title', 'No title available')}\n"
                        f"CONTENT: {clean_text}\n"
                        f"RAW_TEXT_SNIPPET: {raw_snippet}\n"
                        f"---\n"
                    )
                    new_context.append(formatted_result)

            except Exception as e:
                print(f"    -> Search failed with error: {e}")

    print(f"Gathered {len(new_context)} results.")

    return {"context": new_context}


if __name__ == "__main__":
    # Sample market of the agent
    initial_task = "AI Medical Imaging"
    # initial_task = "AI Supply Chain Logistics"

    # Sample initial state
    test_state = {
        "task": initial_task,
        "plan": [
            'site:crunchbase.com "AI supply chain logistics"',
            'site:pitchbook.com "AI supply chain logistics" funding',
            'site:cbinsights.com "AI supply chain logistics" startups',
            'site:techcrunch.com "AI supply chain logistics" latest news',
            'site:dealroom.co "AI supply chain logistics" emerging companies',
        ],
        "context": [],
        "feedback": "",
        "final_report": "",
        "is_complete": False,
    }

    # Run the node manually
    new_state_data = executor_node(test_state)

    print("\n--- EXECUTOR TEST RESULTS --- ")
    for i, data in enumerate(new_state_data["context"], 1):
        print(f"\n--- Search Result {i} ---")
        print(data[:1000] + "...\n")
