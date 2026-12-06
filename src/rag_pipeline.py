from llm_client import make_client          # 1. load Gemma FIRST
client = make_client()                      #    (Gemma 4 E2B by default)

from retriever import search                # 2. then the retriever
from generator import Generator, format_response

gen = Generator(client)

question = "how to apply new driving license"
chunks = search(question, k=4, min_score=0.45)   # list of Chunk objects from retriever.py
result = gen.answer(question, chunks)            # prompt -> Gemma -> citation check
print(format_response(result))