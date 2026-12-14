import os
from anthropic import Anthropic

client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

response = client.messages.create(
model="claude-sonnet-5",
max_tokens=300,
messages=[
{"role": "user", "content": "In one sentence, what does an AI engineer actually do day to day?"}
]
)

print(response.content[0].text)