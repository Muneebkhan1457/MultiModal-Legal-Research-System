# Multimodal Legal RAG — Production Upgrade Roadmap

This document is a complete, standalone implementation plan. Any coding agent picking this up mid-way (even with no memory of prior conversations) should be able to read this file, understand exactly where the project stands, and continue implementation from wherever the checklist below says is next.

## Context for the agent

This is an existing, working project: a bilingual (Urdu/English) multimodal RAG system for Pakistani legal research. Backend is FastAPI + a 15-node LangGraph pipeline. Frontend is React (Vite) + Tailwind. Vector DB is Qdrant Cloud. LLM calls currently go directly to Mistral (`mistral-small-latest` for generation, `mistral-embed` for embeddings) with Groq as a manual fallback. Memory is SqliteSaver (short-term) + Qdrant (`user_memories`, long-term).

The core RAG system is fully built, debugged, and demo-verified working end to end (ingestion, OCR, retrieval, reranking, generation, citation verification, cross-reference conflict detection, HITL review, bilingual support). This roadmap does NOT touch that core logic. It adds a production-readiness layer on top of it.

**Read `MASTER_BUILD_GUIDE_Multimodal_Legal_RAG_v2.md` first** for the existing architecture, tech stack, and Part A restrictions (keep changes simple, readable, and scoped — don't refactor beyond what each phase asks for).

Do NOT break any currently-working functionality. After every phase below, re-run the core demo queries (English statute question, Urdu leave question, combined cross-collection question, OCR resolve flow, conflict detection, abstention on unrelated question) to confirm nothing regressed.

---

## Phase 1 — LLM Gateway (LiteLLM)

**Goal:** Replace direct Mistral/Groq SDK calls with a unified LiteLLM gateway layer, so all LLM calls in the project go through one consistent interface with automatic retry, fallback, and cost tracking.

**Why:** Currently Mistral and Groq are called separately and inconsistently across the codebase (`_get_mistral_client()` singleton pattern in `pipeline.py`, plus a manual fallback mentioned in the tech stack). LiteLLM standardizes this into one call shape and adds retry/fallback/budget features without hand-rolling them.

### Steps

1. Add `litellm` to `requirements.txt`.
2. Find every place in `src/` that currently calls Mistral or Groq directly (generation calls in `node_12_answer_generation`, cross-reference LLM calls in `node_10_cross_reference`, embedding calls in `src/indexing/embed.py`, classifier calls if an LLM-based classifier exists). List them all before changing anything.
3. Create a single new module `src/llm/gateway.py` that wraps LiteLLM's `completion()` call, configured with:
   - Primary model: `mistral/mistral-small-latest`
   - Fallback model: `groq/<appropriate groq model>`
   - Automatic retry (e.g. 2 retries with backoff) on transient errors (the project has already seen real Mistral 503 errors during testing — this should now be handled automatically instead of manually)
   - Basic cost/token logging per call (litellm has built-in usage tracking, log it to stdout for now, this will feed Langfuse in Phase 2)
4. Replace every call site identified in step 2 with a call through `src/llm/gateway.py`, preserving the exact same function signatures/return shapes so nothing downstream breaks.
5. Do NOT touch the embedding call unless LiteLLM also cleanly supports Mistral embeddings — if it doesn't, leave `embed.py` as-is and note that clearly.
6. Test: re-run the core demo queries. Confirm answers are identical in quality to before. Confirm that if you simulate a Mistral failure (e.g. temporarily use a bad API key), the system automatically falls back to Groq instead of just erroring out.
7. Report: which call sites were migrated, what LiteLLM config was used, and the before/after behavior on a simulated failure.

---

## Phase 2 — Observability (Langfuse)

**Goal:** Add end-to-end tracing across the 15-node LangGraph pipeline so every query's full execution (which nodes ran, how long each took, what each node returned, token cost per LLM call) is visible in a dashboard.

**Why:** This project has repeatedly needed manual print-statement debugging to figure out what a given node actually did for a given query. Langfuse replaces that with a proper trace viewer, and it's a strong, legitimate resume/portfolio signal for "AI observability" work.

### Steps

1. Add `langfuse` to `requirements.txt`. Set up a free Langfuse Cloud account (or self-hosted if preferred) and get API keys, added to `.env` (`LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST`).
2. Wrap the compiled LangGraph invocation (`run_compiled_pipeline()` in `pipeline.py`) with Langfuse's LangChain/LangGraph callback handler, so every node execution in the graph is automatically traced without manually instrumenting each node.
3. Additionally, tag each trace with useful metadata: `conversation_id`, `language`, `user_id`, and whether the query abstained — so traces are filterable in the Langfuse dashboard.
4. Confirm the LiteLLM calls from Phase 1 are also captured with token counts and cost in the trace (Langfuse has native LiteLLM integration — use it if available instead of hand-rolling cost logging).
5. Test: run a few demo queries, then open the Langfuse dashboard and confirm you can see the full node-by-node trace for each one, with latency per node and total cost per query.
6. Report: screenshot or description of what a trace looks like, and confirm no regression in query behavior or added latency beyond what's expected from tracing overhead.

---

## Phase 3 — Lightweight Custom Guardrails

**Goal:** Add a small, targeted guardrail layer — not a full guardrails framework (NeMo Guardrails and AWS Bedrock Guardrails were both considered and explicitly rejected: NeMo is heavyweight and poorly suited to LangGraph, Bedrock would introduce an unnecessary AWS lock-in dependency into a Mistral-based stack). CRAG grading and citation verification already handle most hallucination-guardrail territory; this phase covers what they don't.

### Steps

1. Create `src/guardrails/checks.py` with two focused checks:
   - **PII redaction check**: before an answer is returned to the user, scan the generated answer text for patterns that look like Pakistani CNIC numbers (`#####-#######-#`), phone numbers, or email addresses that appear in retrieved chunks but weren't part of what the user asked about, and redact them (replace with `[REDACTED]`) unless the user's own query was specifically about that data. Keep the pattern-matching simple (regex-based), not an ML model.
   - **Legal disclaimer injection**: after any answer that is NOT abstained (i.e. `abstained: false`), append a short, consistent disclaimer noting the answer is AI-generated legal research assistance, not a substitute for professional legal advice. Make this configurable (on/off) via an environment variable, since it changes the API response.
2. Wire both checks into the pipeline, after `node_9_citation_verification` and before the final response is returned (either as a new lightweight node, or as a post-processing step in the `/chat` route — whichever is less invasive to the existing 15-node graph).
3. Add a very basic prompt-injection input check: before the query enters the pipeline, check if it contains obvious injection patterns (e.g. "ignore previous instructions", "you are now..."） and log a warning if detected (don't block the query outright unless you're confident it's safe to do so without breaking legitimate legal questions that might innocently contain similar phrasing).
4. Test: confirm a query containing a fake CNIC-like number in a retrieved chunk gets redacted in the final answer. Confirm the disclaimer appears correctly. Confirm normal demo queries are unaffected in substance.
5. Report: what was added, where it was wired in, and test results for each check.

---

## Phase 4 — Dockerize

**Goal:** Containerize both the backend and frontend so the whole system can run with a single `docker-compose up`.

### Steps

1. Write a `Dockerfile` for the backend (`src/`) — Python 3.11+ base image, install `requirements.txt`, expose port 8000, run via `uvicorn`. Be mindful of the BGE reranker model download (first run will download ~1.1GB) — document this in the Dockerfile comments or README so it's not mistaken for a hang.
2. Write a `Dockerfile` for the frontend (`frontend/`) — multi-stage build (Node build stage → static file serve via nginx or a lightweight server), expose port 5173 or the appropriate production port.
3. Write a `docker-compose.yml` at the project root that runs both services, wires up environment variables via `.env`, and sets appropriate network/port mappings so the frontend can reach the backend.
4. Add a `.dockerignore` for both (exclude `venv/`, `node_modules/`, `__pycache__/`, `data/uploads/`, log files, etc.)
5. Test: `docker-compose up --build` from a clean clone, confirm both services start, confirm the app is reachable and a demo query works end to end inside the containers.
6. Report: any changes needed to make the app container-friendly (e.g. hardcoded `localhost` URLs that needed to become configurable), and confirm the full demo flow works in the containerized version.

---

## Phase 5 — CI/CD (GitHub Actions)

**Goal:** Automated build and test pipeline that runs on every push/PR.

### Steps

1. Create `.github/workflows/ci.yml` that, on every push to `main` and every pull request:
   - Installs backend dependencies and runs whatever tests exist in `tests/`
   - Builds the backend Docker image (from Phase 4) to confirm it builds cleanly
   - Installs frontend dependencies and runs `npm run build` to confirm the frontend builds cleanly
2. Keep this stage test/build-only, not deploy-only — do not push images or deploy anything yet, that's Phase 6.
3. Add appropriate secrets handling notes (don't commit real API keys; use GitHub Actions secrets for anything the CI needs, like a test Mistral key if tests require one — or mock/skip LLM-dependent tests in CI if no key is available).
4. Test: push a small, harmless change and confirm the GitHub Actions workflow runs and passes.
5. Report: the final workflow file and a link/description of a passing run.

---

## Phase 6 — AWS Deployment

**Goal:** Deploy the containerized app to AWS, following the free-tier-friendly approach already scoped in the original master build guide's Phase 9 (EC2 + Docker, not a larger production-scale setup).

### Steps

1. Confirm AWS account and credentials are available. Use EC2 (t2.micro or similar free-tier eligible instance) as originally scoped — do not jump to ECS/Fargate/EKS unless there's a specific reason to increase scope, since the original design explicitly limits this to MVP/demo scale, not production scale for all 130,000+ lawyers.
2. Provision an EC2 instance, install Docker + Docker Compose on it.
3. Extend the GitHub Actions workflow from Phase 5 with a deploy step (triggered manually or on merge to `main`) that:
   - Builds and pushes Docker images to a registry (Docker Hub or AWS ECR — ECR is more natural if staying within AWS, but Docker Hub is simpler for a free-tier demo project)
   - SSHs into the EC2 instance (or uses an appropriate AWS deploy action) and pulls + restarts the containers via `docker-compose`
4. Set up basic environment variable / secrets management on the EC2 instance (`.env` file, not committed, populated manually or via a secure copy step in the deploy workflow).
5. Confirm Qdrant Cloud and Mistral API are reachable from the EC2 instance (outbound network, correct security group rules).
6. Test: after deployment, hit the public EC2 IP/URL and confirm a full demo query works end to end from the deployed instance.
7. Report: the final deployment setup, the public URL (if shareable), and confirmation that the live deployed instance passes the same core demo queries as local.

---

## Order and Dependencies

Do these phases strictly in order: 1 → 2 → 3 → 4 → 5 → 6. Each phase builds on the previous one (Langfuse in Phase 2 wants LiteLLM's cost data from Phase 1; Docker in Phase 4 should containerize the guardrails-and-observability-equipped app from Phases 1-3; CI/CD in Phase 5 builds the Docker image from Phase 4; deployment in Phase 6 needs the CI/CD pipeline from Phase 5).

Do not skip ahead. If a phase can't be completed for a real blocking reason (e.g. no AWS account available yet), stop and report that clearly rather than skipping to the next phase.

## Constraints that apply to every phase

- No em-dashes in any generated documentation or code comments, per project style preference.
- Keep changes minimal and targeted — don't refactor working code beyond what each phase requires.
- After every phase, re-verify the core demo queries still work (this project has a history of new changes silently breaking working functionality — do not skip this check).
- Do not remove or weaken any existing safety/quality mechanism (CRAG grading, citation verification, HITL review) while adding these new layers.