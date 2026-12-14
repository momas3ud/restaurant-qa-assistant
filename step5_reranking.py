import os
import numpy as np
import voyageai
from anthropic import Anthropic

# --- Setup clients ---
vo = voyageai.Client(api_key=os.environ["VOYAGE_API_KEY"])
client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

# --- 1. Load your 6 restaurant data files ---
files = {
    "menu": "restaurant_menu.csv",
    "hours": "restaurant_hours.csv",
    "faqs": "restaurant_faqs.csv",
    "policies": "restaurant_policies.txt",
    "specials": "restaurant_specials.csv",
    "contact": "restaurant_contact.txt",
}
documents = [(name, open(path).read()) for name, path in files.items()]
doc_texts = [text for _, text in documents]

def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# --- 2. Pre-compute document embeddings once (Stage 1 material) ---
doc_embeddings = vo.embed(doc_texts, model="voyage-3.5", input_type="document").embeddings

# --- 3. Test questions (add as many as you want) ---
test_questions = [
    "What time do you open on Sunday?",
    "What are today's specials and can I dine in?",
    "What's the wifi password?",  # the one that broke pure embedding threshold last time
]
query_embeddings = vo.embed(test_questions, model="voyage-3.5", input_type="query").embeddings

# Stage 1 is deliberately loose here - it only exists to trim obviously-unrelated
# docs before the (slower, more expensive) reranker looks at them. At 6 docs total
# it barely matters; at thousands of docs, this is what keeps reranking affordable.
CANDIDATE_FLOOR = 0.30

for question, query_embedding in zip(test_questions, query_embeddings):
    print(f"\n{'='*60}\nQ: {question}")

    # --- Stage 1: embeddings narrow down to a candidate shortlist ---
    embed_scores = [
        (documents[i][0], cosine_similarity(query_embedding, doc_embeddings[i]))
        for i in range(len(documents))
    ]
    embed_scores.sort(key=lambda x: x[1], reverse=True)
    candidates = [name for name, score in embed_scores if score >= CANDIDATE_FLOOR]
    print(f"Stage 1 (embeddings) candidates: {candidates}")

    # --- Stage 2: reranker reads the question against each candidate doc, jointly ---
    candidate_texts = [next(t for n, t in documents if n == name) for name in candidates]
    rerank_result = vo.rerank(question, candidate_texts, model="rerank-2.5")

    print("Stage 2 (rerank) scores:")
    for r in rerank_result.results:
        print(f"  {candidates[r.index]}: {r.relevance_score:.3f}")

    # Keep only what the reranker actually considers relevant.
    # Start conservative - tune this after seeing real numbers, same as before.
    RERANK_FLOOR = 0.5
    final_docs = [candidates[r.index] for r in rerank_result.results if r.relevance_score >= RERANK_FLOOR]
    print(f"Final docs sent to Claude: {final_docs}")

    if not final_docs:
        print("A: No relevant information found in the data.")
        continue

    top_texts = [f"--- {name} ---\n{next(t for n, t in documents if n == name)}" for name in final_docs]
    combined_context = "\n\n".join(top_texts)

    # --- 4. Send only the reranker-approved docs to Claude ---
    response = client.messages.create(
        model="claude-sonnet-5",
        max_tokens=500,
        messages=[{
            "role": "user",
            "content": (
                "Using this restaurant data, answer the question. "
                "If the data doesn't contain the answer, say so clearly instead of guessing.\n\n"
                f"Data:\n{combined_context}\n\nQuestion: {question}"
            )
        }]
    )
    answer = next(block.text for block in response.content if block.type == "text")
    print(f"A: {answer}")
