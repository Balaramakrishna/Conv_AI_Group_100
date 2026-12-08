Problem statement P37
<h1>Project Purpose</h1>
The project is a conversational assistant that helps citizens get quick, reliable answers about Parivahan services, such as vehicle registration, vehicle tax, driving licences, fees and appointments. It retrieves the relevant passages from the official Parivahan FAQ and generates short answers that cite the page and section they came from, so people don't have to search through a long document, and it declines to answer when the FAQ doesn't cover the question.
<br>

<h1>Architecture</h1>

One typed line goes through the seven numbered steps below (the numbers match the diagram). Colours show which team member owns each part: blue is Counter 1 (retrieval), orange is Counter 2 (grounded generation), purple is Counter 3 (conversation workflow and app).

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

<h1>Setup</h1>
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

<h1>Expected Input/Output</h1>
<br>

<h1>Tests</h1>
<br>


<h1>Limitations</h1>
<li>The assistant relies on a single 45-page FAQ PDF, so it can only be as complete and current as that document.</li>
<li>Many answers depend on state policy ("as per state policy", "available in some states only"), so it cannot give state-specific rules, fees or availability.</li>
<li>It cannot look up live application status, fill forms, take payments or give legal or eligibility advice. It works in English only and never asks for personal identifiers.</li>
<li>A small Gemma model may still misstate details despite citation checks, and the similarity threshold can wrongly refuse a valid question or let a loosely related one through. It is also slow without a GPU.</li>
<br>

<h1>Team Ownership</h1>
<br><br>