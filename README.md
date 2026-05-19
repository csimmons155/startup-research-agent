# Autonomous Startup Market Research Agent

A containerized AI research assistant that performs deep-dive market landscaping and competitive analysis given a specific industry or niche. 

## Business Impact & Value Proposition

**For the Casual User & Independent Researcher:**
Researching a new niche (e.g. "AI Legal Tech" or "Creator Economy") usually requires hours of manual web searches, reading dozens of articles, and composing notes. This tool acts as your personal, automated analyst, where you simply type in a topic, and in under 3 minutes, the agent searches the web, extracts the most relevant facts, cross-references it with internal storage, and formats it into a highly polished, detailed report. It transforms hours of tedious cognitive labor into a single click.

**For Enterprise Use Case:**
* Rapidly landscape a target company's sector before initial meetings.
* Identify emerging niches and the key startups operating within them.
* Reduce research overhead by automating the data-gathering phase of strategic planning.

## System Architecture

This project uses a microservice architecture to separate the AI reasoning engine from the user interface, allowing both to scale independently.

* **Agentic Reasoning:** **LangGraph** & **LangChain** (powers the Planner $\rightarrow$ Executor $\rightarrow$ Critic $\rightarrow$ Reporter cyclic workflow)
* **Backend Engine:** **FastAPI** & **Uvicorn** (handles the asynchronous API and agent processing)
* **Frontend UI:** **Streamlit** (provides a clean, interactive user experience with real-time polling)
* **Vector Database (Memory):** **ChromaDB** (stores and retrieves semantic knowledge/RAG)
* **Product Analytics:** **PostHog** (tracks events like `report_requested` and `report_viewed`)
* **Observability:** **LangSmith** (tracks the LLM's processing and token usage)
* **Deployment:** **Docker** (containerizes the app into isolated virtual networks)

## Repository Structure

### Root Directory
* `.env.example`: Template detailing the required API keys (OpenAI, PostHog, Tavily, LangSmith) needed to run the platform.
* `rag-db/`: Local folder mounted as a Docker volume to persist the ChromaDB vector database between container restarts. Contains scripts to ingest data from `startup_data.json` and verify data presence in local db.

### Backend Microservice (`/backend`)
* `main.py`: The entry point for the FastAPI server. It exposes the `/api/research` and `/api/status` endpoints and handles the asynchronous job queue.
* `graph.py`: The core LangGraph state machine that illustrates the cyclical routing logic between the agent nodes.
* `planner.py`: The initial agent node that analyzes the user's topic and drafts a strategic research plan and specific search queries.
* `executor.py`: The action node that executes web searches (via Tavily) and queries the local vector database (via ChromaDB) to gather relevant raw data.
* `critic.py`: The evaluation node that reviews the gathered data. If the data is insufficient, it routes it back to the Executor node for to gather more data.
* `reporter.py`: The final node that synthesizes the approved research into the formatted Markdown report.

### Frontend Microservice (`/frontend`)
* `app.py`: The Streamlit user interface that captures user input, manages the polling loop to check backend job status, renders the final report, and sends telemetry events to PostHog.


## How to Boot Up the Application

This application runs entirely inside Docker containers:

### 1. Clone the repository
```bash
git clone [https://github.com/yourusername/autonomous-research-agent.git](https://github.com/yourusername/autonomous-research-agent.git)
cd autonomous-research-agent
```
### 2. Setup API keys
```bash
cp .env.example .env
```
Fill in your private API keys
### 3. Launch the microservices
```bash
docker compose up --build
```
#### 4. Access the application 
- The User Interace: open browser and go to `http://localhost:8501`
- Backend API docs: navigate to `http://localhost:8000/docs` to see Swagger documentation.
