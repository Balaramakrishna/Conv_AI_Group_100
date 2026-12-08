Problem statement P37
<h1>Project Purpose</h1>
The project is a conversational assistant that helps citizens get quick, reliable answers about Parivahan services, such as vehicle registration, vehicle tax, driving licences, fees and appointments. It retrieves the relevant passages from the official Parivahan FAQ and generates short answers that cite the page and section they came from, so people don't have to search through a long document, and it declines to answer when the FAQ doesn't cover the question.
<br>

<h1>Architecture</h1>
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