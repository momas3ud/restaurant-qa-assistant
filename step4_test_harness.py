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

# --- 2. Embed all documents once ---
doc_texts = [text for _, text in documents]
doc_embeddings = vo.embed(doc_texts, model="voyage-3.5", input_type="document").embeddings

def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# --- 3. Add as many test questions as you want here ---
# One of these is deliberately unrelated - nothing in your files SHOULD match it well.
test_questions = [
    "What time do you open on Sunday?",
    "What are today's specials and can I dine in?",
    "What's the wifi password?",
    "Do you have vegan options?",
    "Is parking available?",
    "What's your cancellation policy?",
]

# Batch-embed ALL questions in a single Voyage call (avoids rate limits from
# calling .embed() once per question)
query_embeddings = vo.embed(test_questions, model="voyage-3.5", input_type="query").embeddings

THRESHOLD_GAP = 0.07  # tuned earlier: 0.1 too loose, 0.05 too strict, 0.07 worked well

# --- 4. Loop through every question, score, retrieve, and answer ---
for question, query_embedding in zip(test_questions, query_embeddings):
    print(f"\n{'='*60}\nQ: {question}")

    scores = [
        (documents[i][0], cosine_similarity(query_embedding, doc_embeddings[i]))
        for i in range(len(documents))
    ]
    scores.sort(key=lambda x: x[1], reverse=True)
    print(f"Scores: {scores}")

    best_score = scores[0][1]
    top_matches = [(name, score) for name, score in scores if best_score - score <= THRESHOLD_GAP]
    print(f"Included {len(top_matches)} doc(s): {[name for name, _ in top_matches]}")

    top_texts = []
    for name, score in top_matches:
        text = next(t for n, t in documents if n == name)
        top_texts.append(f"--- {name} ---\n{text}")
    combined_context = "\n\n".join(top_texts)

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
