import os
import uuid
import warnings
from typing import Dict, Optional

from dotenv import load_dotenv
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Security, status
from fastapi.responses import RedirectResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel

from graph import app as langgraph_engine

load_dotenv()

# Silence Pydantic serialization warngins from LangSmith tracing
warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")

# Initialize the web server object
api = FastAPI(
    title="Market Landscape API",
    description="Enterprise API for executing multi-agent workflow",
    version="1.0.0",
)

# Temporary in-memory database for storing agent progress in processing requests
JOBS_DB: Dict[str, Dict] = {}

# For security, we use an API key header to authenticate requests
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=True)


# Data model to enforce format for incoming research requests
class ResearchRequest(BaseModel):
    target_niche: str


class JobResponse(BaseModel):
    job_id: str
    status: str
    target_niche: str
    # report field is allowed to be empty while agent is processing
    report: Optional[str] = None


def run_research_task(job_id: str, target_niche: str):
    """
    Runs the LangGraph engine in the background
    """
    try:
        print(f"\n[SERVER] Starting background job {job_id} for: {target_niche}")

        initial_state = {
            "task": target_niche,
            "plan": [],
            "context": [],
            "feedback": "",
            "final_report": "",
            "is_complete": False,
        }

        final_state = langgraph_engine.invoke(initial_state)

        JOBS_DB[job_id]["status"] = "complete"
        JOBS_DB[job_id]["report"] = final_state["final_report"]
        print(f"[SERVER] Job {job_id} completed successfully.")

    except Exception as e:
        print(f"[SERVER] Job {job_id} failed: {str(e)}")
        JOBS_DB[job_id]["status"] = "failed"
        JOBS_DB[job_id]["error"] = f"Error: {str(e)}"


def verify_api_key(api_key: str = Security(api_key_header)):
    """
    Verifies the API key provided in the request.
    """
    expected_api_key = os.getenv("APP_SECRET_KEY")

    if not expected_api_key:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Server configuration error: APP_SECRET_KEY not set",
        )

    if api_key != expected_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key. Access denied.",
        )

    return api_key


# API endpoints
@api.get("/")
async def root():
    """
    Redirects to the Swagger UI documentation for now
    """
    return RedirectResponse(url="/docs")


@api.post("/api/research", response_model=JobResponse)
async def trigger_research(
    request: ResearchRequest,
    background_tasks: BackgroundTasks,
    api_key: str = Depends(verify_api_key),
):
    """
    Receives the target niche, generates unique Job ID, hands off request to background task
    thread, and immediately returns a response with the Job ID.
    """
    job_id = str(uuid.uuid4())

    JOBS_DB[job_id] = {
        "status": "processing",
        "target_niche": request.target_niche,
        "report": None,
    }

    # starts the background task to run the agent
    background_tasks.add_task(run_research_task, job_id, request.target_niche)

    return JobResponse(
        job_id=job_id, status="processing", target_niche=request.target_niche
    )


@api.get("/api/status/{job_id}", response_model=JobResponse)
async def get_job_status(job_id: str, api_key: str = Depends(verify_api_key)):
    """
    Allows client to poll for a status update on a job by Job ID.
    """
    if job_id not in JOBS_DB:
        raise HTTPException(status_code=404, detail="Job not found")

    job_data = JOBS_DB[job_id]

    return JobResponse(
        job_id=job_id,
        status=job_data["status"],
        target_niche=job_data["target_niche"],
        report=job_data["report"],
    )


if __name__ == "__main__":
    import uvicorn

    # Boots server on localhost:8000
    uvicorn.run(api, host="localhost", port=8000)
