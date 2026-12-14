# Restaurant Q&A Assistant

A Python program that answers customer questions about a restaurant (menu, hours, specials, policies, contact info) using embeddings and the Claude API. I built it for the restaurant I manage as a learning project, working with AI (Claude) to generate most of the code. I directed the project, ran and tested each step, and I'm studying the code to understand and extend it.

## How it works
1. Loads six restaurant data files (menu, hours, FAQs, policies, specials, contact).
2. Embeds every document once with Voyage AI (`voyage-3.5`).
3. Embeds the customer's question and scores each document by cosine similarity.
4. Keeps every document within a set gap (`THRESHOLD_GAP = 0.07`) of the best score, so questions that need several sources get all of them.
5. Sends the matching documents and the question to Claude, which answers. The prompt tells Claude to say so if the data doesn't contain the answer, instead of guessing.

## Files
- `step1_first_call.py` to `step3_ask_menu.py`: first API call, loading the menu, asking questions about it
- `step4_embeddings_adaptive.py`: main program (embeddings + adaptive document selection)
- `step4_test_harness.py`: runs six test questions through the pipeline, including questions the data can't answer (for example, the wifi password)
- `step5_reranking.py`: experiment with two-stage retrieval: embeddings pick candidates, then a Voyage reranker (`rerank-2.5`) filters them before Claude answers
- `restaurant_*.csv` / `.txt`: the restaurant data files

## Setup
1. Install Python 3 and run `pip install anthropic voyageai numpy`
2. Set your keys as environment variables (never put keys in the code): `ANTHROPIC_API_KEY` and `VOYAGE_API_KEY`
3. Run `python step4_embeddings_adaptive.py`

## Limitations and next steps
- Each file is embedded whole; splitting files into smaller chunks would help with long documents.
- The thresholds (0.07 gap, 0.30 and 0.5 reranker floors) are starting values and need more testing.
- Command line only; not deployed.
