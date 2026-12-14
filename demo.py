import collections
import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

# Load environment variables from .env in the project directory
load_dotenv(Path(__file__).resolve().with_name(".env"))

# Initialize Groq client and context window memory (retains last 20 messages)
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise ValueError("GROQ_API_KEY not found in environment or .env file.")
client = Groq(api_key=api_key)
memory = collections.deque(maxlen=20)

# Active open-source models supported on Groq
MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b"
]

def chat(message):
    memory.append({"role": "user", "content": message})
    
    # Try each active fallback model sequentially until one succeeds
    for model in MODELS:
        try:
            completion = client.chat.completions.create(
                model=model,
                messages=list(memory)
            )
            reply = completion.choices[0].message.content
            memory.append({"role": "assistant", "content": reply})
            return reply
        except Exception as e:
            print(f"[{model}] Failed: {e}")
            continue
            
    # Rollback last message from memory if all APIs fail
    memory.pop()
    return "Error: Unable to connect to fallback models. Please check your network or API key."

if __name__ == "__main__":
    print("Chatbot Ready! Type 'exit' or 'quit' to stop.\n")
    while True:
        try:
            user_input = input("You: ")
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        cleaned = user_input.strip().strip("'\"").strip().lower()
        if cleaned in {"exit", "quit"}:
            print("Goodbye!")
            break
        if user_input.strip():
            print(f"Chatbot: {chat(user_input)}\n")