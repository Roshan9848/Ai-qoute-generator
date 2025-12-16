from flask import Flask, render_template
from transformers import pipeline
import random

app = Flask(__name__)

# Lazy-initialize the generator so importing the module doesn't
# trigger a large model download on startup.
generator = None

prompts = [
    "Give me a motivational quote about success.",
    "Generate an inspirational quote for students.",
    "Write a positive quote about hard work.",
    "Give a quote about learning and growth."
]


def get_generator():
    global generator
    if generator is None:
        try:
            generator = pipeline("text-generation", model="distilgpt2")
        except Exception:
            generator = None
    return generator


@app.route("/")
def home():
    prompt = random.choice(prompts)
    gen = get_generator()
    if gen is None:
        # Fallback if the transformers pipeline cannot be loaded.
        quote = "Keep going — small steps add up."
    else:
        result = gen(
            prompt,
            max_length=50,
            num_return_sequences=1
        )
        quote = result[0].get("generated_text", "").strip()
    return render_template("index.html", quote=quote)


if __name__ == "__main__":
    app.run(debug=True)