import openai
import config
import os

# =========================
# Configuration
# =========================

openai.api_key = config.api_key

USE_MOCK = True  # 🔥 Set to False to use real API

# =========================
# Helper: Mock Response
# =========================

def mock_response(text):
    return f"[MOCK RESPONSE] {text}"

# =========================
# Text Generation
# =========================

def generate_text(prompt, max_tokens=50, temperature=0.7):
    if USE_MOCK:
        return mock_response("Once upon a time, a dragon learned Python.")
    
    response = openai.Completion.create(
        engine="davinci-002",
        prompt=prompt,
        max_tokens=max_tokens,
        temperature=temperature
    )
    return response.choices[0].text.strip()

# =========================
# Text Summarizer
# =========================

def text_summerizer(prompt):
    if USE_MOCK:
        return mock_response("keywords, summary, extracted terms")
    
    response = openai.ChatCompletion.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "Extract keywords from the text."},
            {"role":  "user", "content": prompt}
        ],
        temperature=0.5,
        max_tokens=100
    )

    return response.choices[0].message.content.strip()

# =========================
# Poetic Chatbot
# =========================

def poetic_chatbot(prompt):
    if USE_MOCK:
        return mock_response("In ancient days when milk did rest, cheese was born at nature's behest.")
    
    response = openai.ChatCompletion.create(
        model="gpt-33.5-turbo",
        message=[
            {"role": "system", "content": "You are a poetic chatbot."},
            {"role": "user", "content": prompt}
        ],
        temperature=1,
        max_tokens=150
    )

    return response.choices[0].message.content.strip()

# =========================
# Main Execution Block
# =========================

if __name__ == "__main__":
    prompt = "Once upon a time"
    print("Text Generation:")
    print(generate_text(prompt))

    print("\nSummerizer:")
    print(text_summerizer("Artificial intellegence is transforming industries."))

    print("\nPoetic Charbot:")
    print(poetic_chatbot("When was cheese first made?"))