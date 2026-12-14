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

# --- 3. Embed the incoming question ---
question = "What are today's specials and can I dine in?"
query_embedding = vo.embed([question], model="voyage-3.5", input_type="query").embeddings[0]

# --- 4. Score every document ---
def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

scores = [
    (documents[i][0], cosine_similarity(query_embedding, doc_embeddings[i]))
    for i in range(len(documents))
]
scores.sort(key=lambda x: x[1], reverse=True)
print(scores)

# --- 5. ADAPTIVE: include any document within THRESHOLD_GAP of the top score ---
# Instead of a fixed count, this reacts to how confident the ranking actually is.
THRESHOLD_GAP = 0.07  # tune this: smaller = stricter (fewer docs), larger = looser (more docs)
best_score = scores[0][1]
top_matches = [(name, score) for name, score in scores if best_score - score <= THRESHOLD_GAP]

print(f"Included {len(top_matches)} doc(s) within {THRESHOLD_GAP} of top score: "
      f"{[name for name, score in top_matches]}")

# Pull the actual text for each included match
top_texts = []
for name, score in top_matches:
    text = next(t for n, t in documents if n == name)
    top_texts.append(f"--- {name} ---\n{text}")

combined_context = "\n\n".join(top_texts)

# --- 6. Send the combined context to Claude ---
response = client.messages.create(
    model="claude-sonnet-5",
    max_tokens=500,
    messages=[{
        "role": "user",
        "content": f"Using this restaurant data, answer the question.\n\nData:\n{combined_context}\n\nQuestion: {question}"
    }]
)
answer = next(block.text for block in response.content if block.type == "text")
print(answer)
