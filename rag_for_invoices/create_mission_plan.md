# LangGraph React Agent for Invoice Data Extraction and Data Retrieval

Please prepare a mission plan for this project to a file you can name MISSION.md. Break it up into short, single concern phases. Arrange them so that tool calls / file reads can be kept to a minimum. We are working under a context window constraint. Having to read too many files for a single step often triggers a context compaction that slows us down a lot. If you can break up the project into small phases that fit into a single window this will speed up the process massively! You are working on a single Ollama-served model - that means you can spin up sub-agent but will have to be mindful about clashing with them.

## Overview

### Text Extraction Tools

I want you to create an an LLM agent that can use an OCR model to extract invoice data from photos and store them in 4 different ways:

1.) As Markdown files
2.) Into a BM25 search db
3.) Into a vector embedding for cosine-similarity search
4.) As THE GROUND TRUTH into a SQL db + fall-back to the original and processed image file

All of them should be wrapped into MCP tools that the agent can hit on a user request or through a cron job to work through the invoice photos that landed inside the inbox folder. The image will be processed to enhance the readability and then run through the OCR model for text extraction. If the read fails the preprocessing + OCR can be retriggered a limited amount of times with varying parameter for the preprocessing step. Only the best attempt will be held! Once the extraction attempt was successful or the retry limit was reached the original image + the preprocessed image are saved into the outbox folder within a sub-directory with a datestamp as name.

A POC of this app - without the agent part - has already been created here:

* /home/kentaro/Projects/mcp-servers/invoice_extractor

Use this as a template.

### Data Retrieval Tools

The retrieval adds 3 more MCP tools:

1.) The user can now request information on invoice data and the first request should always hit the bm25 search (see exception in step 3 below). The search returns all information of invoices that match the users requests with a cnfidence score and all information the agent needs to request the gournd-truth about those invoices from the SQL database. The agent ALWAYS has to query the ground-truth from the SQL db before answering.
2.) If the bm25 search does not return results with high enough confidence - AND ONLY THEN - the agent can query the vector store as a fall-back. The vector db also returns the information needed to query the final ground truth from the SQL db. The agent should never create an answer from vector db response directly. Both the bm25 and cosine-similarity search lead to step 3 -> getting the ground truth from the SQL db.
3.) The agent now has the information it needs to query the SQL database. The db returns the invoice data and the agent can create the answer from it. The response returns all tracked invoice fields, metadata like the time stamp of ingestion, ERROR state, tracked OCR retries and the path to the markdown RAW text and the original and processed image so that it can decided to return those as by user request.
4.) BM25 / Vector DB By-pass: The user might ask to see all invoices from a specific date, from a specific customer by ID or name, invoices that had ERRORS in their text extrations, as well as combination of these, e.g. customer ID at a specific date. These can be directly queried from the SQL database. If nothing is returned we can assume a typo and retry the regular way with BM25 first, then vector search. We should offer a list of allowed SQL queries for the agent to trigger based on the columns in our SQL table.


### LangGraph Agent

We already have an LangGraph agent that you can use as a template in this project:

* /home/kentaro/Projects/instar-wiki-agent/src/instar_wiki_agent

It also handles a vector store and BM25 retrieval in a different use case. But the code by itself will be useful. Especially check the ChromaDB creation and retrieval - we initially made a mistake here and did not get the cosine-similarity results (the repo now uses the correct code).

The LangGraph should follow the contract we laid down above and use the MCP tools to generate the OCR data or retrieve the data on a user request. It should never interact with the inbox photos or the databases directly. Only when it retrieves the path to a markdown / image file in the outbox directory from the SQL db it may decide to get those files to generate the answer for the user request. But only as a fallback if not enough information was retrieved or the user request those information directly.


### Langfuse

All interaction have to be tracked in Langfuse. Check out the `langfuse_backend` branch of this repo for an implementation of Langfuse into a react agent:

* /home/kentaro/Projects/instar-wiki-agent

All system and content propmts (they don't exist yet - make recommendation what we should use) should have a fall-back default inside the .env file if Langfuse is not available. Also the A/B testing via `production` & `staging` tags has to be build in.
