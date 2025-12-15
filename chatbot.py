from transformers import pipeline

# Load GPT-2 model
chatbot = pipeline("text-generation", model="gpt2")

print("🤖 Chatbot ready! Type 'quit' to exit.")

while True:
    user_input = input("You: ")
    if user_input.lower() == "quit":
        print("Bot: Goodbye!")
        break

    response = chatbot(
        user_input,
        max_length=100,
        num_return_sequences=1,
        do_sample=True,
        temperature=0.7
    )
    print("Bot:", response[0]['generated_text'])
