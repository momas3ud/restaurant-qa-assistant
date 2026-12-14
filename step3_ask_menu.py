"""
STEP 3: Prompt engineering with ALL your real business data

What this does:
- Loads every file you created: menu, hours, FAQs, policies, specials, contact
- Converts each into text
- Combines them all into one prompt so Claude can answer ANY realistic
  customer question using only your real data
- Asks a few different types of questions to test how well it holds up
"""

import os
import pandas as pd
from anthropic import Anthropic

client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

# --- Load the CSV files with pandas ---
menu = pd.read_csv("restaurant_menu.csv")
hours = pd.read_csv("restaurant_hours.csv")
faqs = pd.read_csv("restaurant_faqs.csv")

# Specials is optional - only load it if the file exists
try:
    specials = pd.read_csv("restaurant_specials.csv")
    specials_text = specials.to_string(index=False)
except FileNotFoundError:
    specials_text = "No current specials."

# --- Load the plain text files ---
with open("restaurant_policies.txt", "r") as f:
    policies_text = f.read()

with open("restaurant_contact.txt", "r") as f:
    contact_text = f.read()

# --- Convert the CSV DataFrames into text ---
menu_text = menu.to_string(index=False)
hours_text = hours.to_string(index=False)
faqs_text = faqs.to_string(index=False)

# --- Build one big prompt with everything ---
def ask_question(question):
    prompt = f"""You are a helpful assistant for a restaurant. Answer customer questions
using ONLY the information below. Do not make up anything not listed here.
If the answer isn't in the information provided, say you don't have that information.

MENU:
{menu_text}

HOURS:
{hours_text}

FAQS:
{faqs_text}

SPECIALS:
{specials_text}

POLICIES:
{policies_text}

CONTACT INFO:
{contact_text}

CUSTOMER QUESTION: {question}"""

    response = client.messages.create(
        model="claude-sonnet-5",
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.content[0].text

# --- Test it with a few different types of questions ---
test_questions = [
    "What's the cheapest side dish you have?",
    "Are you open on Sundays?",
    "Do you offer delivery?",
    "What's your address and phone number?",
]

for q in test_questions:
    print(f"\nQ: {q}")
    print(f"A: {ask_question(q)}")
    print("-" * 50)
