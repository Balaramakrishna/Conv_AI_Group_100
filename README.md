Problem statement P37
<h1>Project Purpose</h1>
The project is a conversational assistant that helps citizens get quick, reliable answers about Parivahan services, such as vehicle registration, vehicle tax, driving licences, fees and appointments. It retrieves the relevant passages from the official Parivahan FAQ and generates short answers that cite the page and section they came from, so people don't have to search through a long document, and it declines to answer when the FAQ doesn't cover the question.
<br>

<h1>Architecture</h1>

One typed line goes through four stages: user input, the orchestrator and decision flow, the selected operations (L6 semantic retrieval and L7-L8 grounded RAG), and validated output. The seven numbered steps below match the numbers in the diagram. Colours show which team member owns each part: blue is Counter 1 (retrieval), orange is Counter 2 (grounded generation), purple is Counter 3 (conversation workflow and app). Green arrows (R1 to R3) mark where conversation state is read, amber arrows (W1 to W3) where it is updated and saved, and the red E1 to E5 badges mark error handling.

![System architecture](docs/architecture.png)

**Request flow**

1. `app_cli.py` reads the typed line, shows the reply, and handles `/help`, `/reset`, `/debug` and `/quit`. On start-up it checks that the index files exist and that the models load, and exits with a clear message if not.
2. `preprocess.py` rejects empty, symbol-only and over-long (500 characters) input without calling any model, masks phone, Aadhaar, PAN, e-mail and vehicle or licence numbers, and removes prompt-injection phrases such as "ignore your instructions".
3. `router.py` picks the action: greeting, clarify, decline or answer. It finds which of the 12 services the question is about (keywords plus typo matching). When the question has no service, such as "How long does it take?", it uses the active service from the session to rewrite it (`followup.py`), or asks the user which service they mean.
4. `retriever.py` embeds the query with all-MiniLM-L6-v2 and scores it against the 92 chunks by cosine similarity (plain numpy, no vector database). It returns the top 4. The orchestrator then drops chunks below `MIN_SCORE` (0.30); if none are left the question is declined and the LLM is never called.
5. `generator.py` sends only the kept chunks to the LLM as numbered sources and asks for an answer with `[S#]` citations. A bad citation gets one retry. A refusal or an LLM error produces an ungrounded answer.
6. `validator.py` checks that every cited chunk was retrieved in this turn, that every `[marker]` in the text is a cited chunk, and that the text is not empty. Otherwise the answer is replaced by a "no guidance" text.
7. `orchestrator.py` builds the reply (answer text plus a `Sources:` list, or a fixed decline text), updates the session, saves it, and appends one line to the turn log.

Questions that need no retrieval (invalid input, greetings, clarifications, injection-only input) leave early, so they never reach the retriever or the LLM. These are the dashed lines in the diagram.

**Stored data**

| Data | Location | Written by |
|---|---|---|
| Vector index (92 chunks, 384 dimensions) | `embeddings_chunks/` (`embeddings.npy`, `chunks.jsonl`, `index_meta.json`) | `src/build_index.py`, once, from `docs/parivahan-faq.pdf` |
| Session state (active service, pending question, last 6 turns) | `evidence/sessions/<id>.json` (`SESSION_DIR`) | `session.py`; lets `--session ID` resume a conversation |
| Turn log (masked input, route, chunk scores, citations, latency) | `evidence/logs/turns.jsonl` (`TURN_LOG_PATH`) | `orchestrator.py` |
| Settings | `.env` (copy of `.env.example`) | you |

User input is masked before it reaches the router, the sessions or the logs, so raw phone numbers and IDs are never stored.

**Technology choices**

| Part | Choice | Why |
|---|---|---|
| Embeddings | all-MiniLM-L6-v2 (sentence-transformers) | Small, runs locally, no API key |
| Search | cosine similarity in numpy | 92 chunks, so exact search is instant and needs no vector database |
| Chunking | at most 180 tokens, 40 overlap, with page and section metadata | Keeps steps together and gives each answer a page and section to cite |
| LLM | Hugging Face transformers through `llm_client.py`, chosen with `LLM_MODEL` (Gemma 4 E2B by default; Qwen2.5-3B-Instruct was tested end to end on CPU) | Runs locally, no API key or cost |
| Interface | Command-line chat | Easy to record as unedited transcripts |

**Component interfaces**

- `retriever.search(query, k, min_score)` returns a list of `Chunk` objects (`chunk_id`, `doc_id`, `title`, `section`, `text`, `score`).
- `generator.answer(question, chunks)` returns an `Answer` (`text`, `cited_ids`, `grounded`, `status`).
- `validator.validate(answer, chunks)` returns an `Answer`.
- `orchestrator.handle(session_id, user_text)` returns a `Reply` (`text`, `action`, `sources`, `debug`), where `action` is one of `answer`, `clarify`, `decline`, `invalid`, `greeting`.

**Component-level view and conversation state**

The sequence diagram below shows one question as a series of calls between the components, the data passed in each call, and every point where the session state is read or updated.

![Component-level diagram](docs/component_diagram.png)

The session keeps the active service, a pending clarification question, the number of clarification attempts and the last 6 turns. It is L1-L3 conversation context, not an L5 memory capability.

| Marker | Where | What |
|---|---|---|
| R1 | `orchestrator.handle()` start | `SessionStore.get(id)` loads `evidence/sessions/<id>.json` if it exists, so a session can resume |
| R2 | `router.route()` | reads the active service, pending question and clarify attempts to choose the action |
| R3 | `followup.rewrite()` | reads `session.topic_question()` (the last answered, non-follow-up question) to rewrite follow-ups |
| W1 | `_update_state()` | sets the active service; sets or clears the pending question and clarify attempts |
| W2 | `_update_state()` | adds the turn (masked text, query, action, intent); the last 6 are kept |
| W3 | `SessionStore.save()` | writes `<id>.json` after every usable input (state persistence) |
| W4 | `/reset` | `SessionStore.reset()` clears the session and deletes `<id>.json` |

State reaches retrieval and the LLM only through the rewritten query, for example "Driving licence: what if it expired more than a year ago? (follow-up to: How do I renew my driving licence?)". The LLM never sees the chat history. Invalid and injection-only input never touch the state, and a greeting only adds a turn.

**Error handling**

| Marker | Case | Result |
|---|---|---|
| E1 | empty, over 500 characters or symbols-only input; injection-only input | friendly "invalid" message or a fixed refusal, no model call |
| E2 | no chunk scores at or above `MIN_SCORE` (0.30) | decline "not in the FAQ", the LLM is never called |
| E3 | retrieval or LLM exception | decline, error recorded in the debug output and turn log |
| E4 | cited id not retrieved, markers do not match, or the model refuses | decline instead of showing an unverified answer |
| E5 | start-up: missing index (exit 2) or model load failure (exit 3) | clear message with the rebuild command or the reason |

**Latency, reliability and cost.** Routing and early exits take under 1 ms. The LLM dominates the time: 20 to 50 seconds per answer on a CPU-only laptop, plus a few minutes to load the models on the first start. Every shown answer needs a retrieved, validated citation, and there are four decline paths so the assistant does not guess. Both models run locally, so there are no API fees; the one-time download is about 6 GB for Qwen2.5-3B (10 GB for Gemma) plus 90 MB for the embedding model.

**Decision flow inside the conversation layer**

The diagram below shows how `preprocess.py`, `router.py` and `orchestrator.py` choose the action for each input, the three places the answer path can still end in a decline, and what is saved after every turn.

![Decision flow](docs/components.png)

<br>

<h1>Prerequisites</h1>
<b>Software:</b>
<li>Python 3.12</li>
<li>numpy</li>
<li>pdfplumber</li>
<li>sentence-transformers</li>
<li>torch</li>
<li>transformers</li>
<li>src</li>
<li>git</li>

<br>

<b>Models:</b>
<li>all-MiniLM-L6-v2</li>
<li>gemma-4-E2B-it</li>
<br>

<h1>Installation</h1>
run the following command to install the required python libraries<br>
<li><i>pip install -r requirements.txt</i></li>
<br><br>

<h1>Run Commands:</h1>
<b>Command to generate the embeddings</b>
<li>The current working directory need to be the folder where build_index.py present i.e src.</li>
<li>open command terminal in src folder and run the following command to generate the chunks.jsonl, embeddings.npy, index_meta.json</li>
<li><i>python .\build_index.py --pdf_dir ..\docs --out_dir ..\embeddings_chunks\</i></li>
<br>
<b>Command to run the CLI</b>
<li>run following command from project root<br><i>python -m src.app_cli</i></li>
<br>


<h1>Limitations</h1>
<li>The assistant relies on a single 45-page FAQ PDF, so it can only be as complete and current as that document.</li>
<li>Many answers depend on state policy ("as per state policy", "available in some states only"), so it cannot give state-specific rules, fees or availability.</li>
<li>It cannot look up live application status, fill forms, take payments or give legal or eligibility advice. It works in English only and never asks for personal identifiers.</li>
<li>A small Gemma model may still misstate details despite citation checks, and the similarity threshold can wrongly refuse a valid question or let a loosely related one through. It is also slow without a GPU.</li>
<br>

<h1>Team Ownership</h1>
| Member                     | Registration No                                                                                            | Technical Contribution                                                     | Video timestamp | Demonstrated component                                              | Repository evidence (commit IDs) |
| -------------------------- | ---------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- | --------------- | ------------------------------------------------------------------- | -------------------------------- |
| DEVANSH KAUSHIK            | [2025aa05519](mailto:%320%32%35a%61%30%35%35%319@%77%69%6c%70%2eb%69%74%73-%70%69%6c%61n%69.%61%63.%69%6e) | Session and follow up code                                                 | 11.16 to 16.50  | session and followup work process associated with route python file | 57482f3<br>4b04c6f<br>bcd2dbc    |
| PRASHANT                   | [2025ab05113](mailto:%32%30%325%61b%30%35%31%31%33@wi%6c%70.%62%69%74%73-p%69%6c%61n%69%2eac.i%6e)         | Grounded answer generation + validation for the Citizen Public-Service FAQ | 05.06 to 11.15  | Generator, prompts                                                  | 90b1497<br>f9e00c1               |
| P KUMARA SWAMY             | [2025ab05156](mailto:%32%3025a%6205%31%35%36@wi%6c%70.%62%69t%73%2d%70%69%6can%69.%61c.%69%6e)             | CLI App<br>Orchestrator, preprocess, router<br>Session (Some Part)         | 16.50 to 23.15  | CLI App<br>Orchestrator                                             | 37bd58a<br>b2ed554<br>4da8cc7    |
| RACHUMALLU BALARAMAKRISHNA | [2025ab05298](mailto:2%30%325a%620%352%39%38@w%69%6cp.%62i%74s%2d%70%69%6c%61n%69%2ea%63.i%6e)             | Corpus collection, embedding generation, llm interface                     | 00.00 to 05.06  | Embeddings generation                                               | e8aea87<br>ba1c05d<br>59e09a9    |
<br><br>
