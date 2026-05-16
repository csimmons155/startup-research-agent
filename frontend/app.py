import os
import time
import uuid

import posthog
import requests
import streamlit as st
from dotenv import load_dotenv
from posthog import Posthog

MAX_WAIT_SECONDS = 300  # 5 Minute Ceiling
POLL_INTERVAL = 5  # Poll every 5 seconds
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

load_dotenv()

posthog = posthog.Posthog(os.getenv("POSTHOG_API_KEY"), os.getenv("POSTHOG_HOST"))

# Create mock user_id (in production, this would usually come from the auth system)
if "user_id" not in st.session_state:
    st.session_state.user_id = f"pe_analyst_{uuid.uuid4().hex[:8]}"

# Define UI layout
st.set_page_config(page_title="Venture Landscape AI", page_icon="📈", layout="wide")
st.title("📈 Venture Capital Landscape Analyst")
st.markdown("Generate deep-dive analyses of potential venture capital opportunities.")

with st.sidebar:
    st.header("Search Parameters")
    target_niche = st.text_input(
        "Target Niche or Topic", placeholder="e.g. AI Medical Imaging"
    )
    generate_button = st.button("Generate Analysis", type="primary")

    st.divider()
    st.caption(f"Logged in as: {st.session_state.user_id}")

# Connect to Backend
if generate_button:
    if not target_niche:
        st.error("Please enter a target niche.")
    else:
        # FIRE EVENT: Tell PostHog that user clicked button
        posthog.capture(
            distinct_id=st.session_state.user_id,
            event="report_requested",
            properties={"topic_searched": target_niche},
        )
        # Force the network request
        posthog.flush()

        with st.spinner("Submitted search to agent..."):
            try:
                # Generate header with secret key to access backend
                headers = {
                    "X-API-Key": os.getenv("APP_SECRET_KEY"),
                    "Content-Type": "application/json",
                }

                # Generate request payload
                payload = {"target_niche": target_niche}

                # Generate request to FastAPI backend
                response = requests.post(
                    f"http://{BACKEND_URL}/api/research", headers=headers, json=payload
                )

                if response.status_code == 200:
                    job_data = response.json()
                    job_id = job_data.get("job_id")
                    status = "processing"
                    report_content = None

                    # Placehold in UI for status updates
                    status_display = st.empty()
                    start_time = time.time()

                    while status == "processing":
                        status_display.info("Processing....")
                        elapsed_time = time.time() - start_time

                        if elapsed_time > MAX_WAIT_SECONDS:
                            status_display.error(
                                "Timeout: Agent is taking longer than expected. Please check LangSmith for details."
                            )
                            # FIRE EVENT: If agent takes longer than expected
                            posthog.capture(
                                distinct_id=st.session_state.user_id,
                                event="request_timeout",
                                properties={
                                    "job_id": job_id,
                                    "elapsed_time": elapsed_time,
                                },
                            )
                            # Force the network request
                            posthog.flush()
                            break

                        status_res = requests.get(
                            f"http://{BACKEND_URL}/api/status/{job_id}",
                            headers=headers,
                        )

                        if status_res.status_code == 200:
                            current_data = status_res.json()
                            status = current_data.get("status")

                            if status == "complete":
                                status_display.empty()
                                st.success("Analysis complete.")
                                report_content = current_data.get("report")
                                break
                            elif status == "failed":
                                status_display.error(
                                    "Agent encountered an unrecoverable error."
                                )
                                break

                        # Wait for 5 seconds before checking status again
                        time.sleep(POLL_INTERVAL)

                    if report_content:
                        st.markdown("---")
                        st.markdown("## Search Results")
                        # Escape $ to prevent streamlit from triggering LaTeX math encoding
                        st.write(report_content.replace("$", r"\$"))

                        # FIRE EVENT: Tell PostHog that user viewed report (completion rate)
                        posthog.capture(
                            distinct_id=st.session_state.user_id,
                            event="report_viewed",
                            properties={"job_id": job_id},
                        )
                        # Force the network request
                        posthog.flush()

                else:
                    st.error(f"Submission failed: {response.status_code}")

            except Exception as e:
                st.error(f"Connection error: {e}")
