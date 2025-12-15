from flask import Flask, render_template, request, jsonify
from transformers import AutoTokenizer
from huggingface_hub import InferenceClient
import os

# --- Configuration ---
# It's best practice to use environment variables for sensitive data like tokens.
# For local development, you can set this in your terminal before running the app:
# export HUGGING_FACE_HUB_TOKEN="your_hf_token"
# For cloud deployment, these are set in the platform's configuration settings.
HF_TOKEN = os.environ.get("HUGGING_FACE_HUB_TOKEN")
MODEL_ID = "CohereForAI/c4ai-command-r-v01"  # A model that works well with the Cohere tokenizer

# --- Initialization ---
app = Flask(__name__)

# Initialize tokenizer and inference client
# This is done once when the application starts to be efficient.
try:
    if not HF_TOKEN:
        print("Warning: HUGGING_FACE_HUB_TOKEN environment variable not set. Private models may not be accessible.")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=HF_TOKEN)
    client = InferenceClient(model=MODEL_ID, token=HF_TOKEN)
except Exception as e:
    print(f"Error initializing tokenizer or inference client: {e}")
    # In a real app, you might want to handle this more gracefully
    tokenizer = None
    client = None

# --- Mock RAG Data ---
# In a real application, this would come from a vector database (e.g., FAISS, ChromaDB)
# built from your CPG documentation, FAQs, and scenarios.
documents = [
    { "title": "CPG Intro", "text": "Clinical Practice Guidelines (CPGs) provide recommendations for optimizing patient care." },
    { "title": "FAQ: CPG Updates", "text": "CPGs are updated periodically based on new evidence. The last update was in Q2 2023." },
    { "title": "Scenario: Patient with Symptom X", "text": "For a patient presenting with symptom X, the recommended first step is test Y."}
]

def search_documents(query: str) -> list[dict]:
    """
    A mock function to simulate searching for relevant documents.
    In a real implementation, this would query a vector database.
    For now, it returns all documents for demonstration.
    """
    print(f"Searching for documents related to: '{query}'")
    # A real implementation would use vector similarity search here.
    return documents

# --- Flask Routes ---
@app.route("/")
def index():
    """Render the main chat page."""
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    """Handle chat requests."""
    if not client or not tokenizer:
        return jsonify({"error": "Chatbot is not initialized properly. Check server logs."}), 500

    data = request.get_json()
    user_message = data.get("message")

    if not user_message:
        return jsonify({"error": "No message provided"}), 400

    try:
        # 1. Retrieve relevant documents (This is the RAG part)
        retrieved_docs = search_documents(user_message)

        # 2. Construct the prompt using the grounded generation template
        conversation = [{"role": "user", "content": user_message}]
        
        # The Cohere tokenizer has a specific template for RAG that you can leverage
        prompt = tokenizer.apply_grounded_generation_template(
            conversation,
            documents=retrieved_docs,
            tokenize=False,
            add_generation_prompt=True,
        )

        # 3. Call the model via the Inference Client
        response_text = client.text_generation(prompt, max_new_tokens=512)
        
        return jsonify({"response": response_text})

    except Exception as e:
        print(f"An error occurred: {e}")
        return jsonify({"error": "An error occurred while processing your request."}), 500

if __name__ == "__main__":
    # For production, use a proper WSGI server like Gunicorn: gunicorn -w 4 app:app
    app.run(debug=True, port=5000)