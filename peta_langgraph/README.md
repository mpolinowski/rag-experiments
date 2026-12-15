# peta_langgraph — a lean PoC for Peta

A LangGraph agent that reads live INSTAR camera state and executes
human-approved write plans — **while holding zero camera credentials on disk**.

The agent's entire secret surface is one Peta access token. The camera password
lives only inside Peta's encrypted vault and is injected into the spawned
camera MCP server at launch. The falsifiable check for the whole repo:

    grep -riE "192\.168\.2\.2[0-9]{2}|INSTAR_DEVICE" src/ .env
    # must return nothing — and the agent still talks to the camera
    # (the literal address is deliberately never written into tracked files)

## Motivation

An agent with tool access to real infrastructure is only as safe as the
credentials its execution environment happens to carry. The default pattern —
device secrets in `.env`, basic-auth headers hand-built in application code —
scales badly: every new integration reinvents credential management, and every
agent gets whatever the environment file leaks.

Peta changes where authority lives. Agents receive limited access tokens instead
of actual API credentials; sensitive operations can require human approval; tool
execution becomes auditable; credentials are managed centrally in an encrypted
vault (PBKDF2-SHA256 → AES-256-GCM). The strongest selling point is not
encryption — it is separating **the authority to request an operation** from
**the authority to execute it** with privileged credentials.

This repo is a deliberately lean proof of that boundary: one camera, two tools
(read / write), writes gated behind human approval. No vector store, no wiki RAG,
no multi-agent machinery. If the boundary holds here, it holds for the next
integration too.

## Setup

Prerequisites: Docker (Peta core on `:3002`, Console on `:3100`, two Postgres
containers), Ollama serving `qwen4:latest` on `:11434`.

1. **Clone and install**

        uv sync

2. **Configure the agent's only secrets**

        cp .env.example .env

   Fill in `peta_owner_token` and `peta_api_token` (Console → Access Tokens).
   Never put the camera IP or password here — if a device secret ever lands in
   this file, the integration has failed.

3. **Register the camera server and seed the vault**

        python register_camera_server.py

   On a cold start the script prompts for the camera base URL, username and
   password (hidden input), registers the RestApi server through Peta's Admin
   API, stores the credential in the vault, and grants per-tool permissions for
   both registered users. The password never touches disk.

4. **Run the agent**

        uv run peta-langgraph

   Read-only questions answer directly; write plans pause on an `interrupt()`
   and execute only after explicit approval.

## Console UI

![Peta - UI Login](./assets/Peta_Langgraph_Secrets_Vault_01.png)

![Peta - UI Overview](./assets/Peta_Langgraph_Secrets_Vault_02.png)

![Peta - UI Create First Access Token](./assets/Peta_Langgraph_Secrets_Vault_03.png)

![Peta - UI Configure First Access Token](./assets/Peta_Langgraph_Secrets_Vault_04.png)

![Peta - UI First Access Token Created](./assets/Peta_Langgraph_Secrets_Vault_05.png)

![Peta - UI Add a MCP Tool Overview Page](./assets/Peta_Langgraph_Secrets_Vault_06.png)

![Peta - UI Custom MCP Tool Added](./assets/Peta_Langgraph_Secrets_Vault_07a.png)

![Peta - UI Custom MCP Tool Added](./assets/Peta_Langgraph_Secrets_Vault_07b.png)

> __Note__: You can find the server configuration used in the screenshots above under `./peta_langgraph/peta/instar-camera-restapi.yaml`

See `EVIDENCE.md` for the durable proof log and `MISSION.md` for the phase
plan, issues & resolutions, and response-code classification.
