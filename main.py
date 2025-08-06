from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate

template = """
Answer the question below.

Here is the conversation history: {context}

Question: {question}

Answer:
"""

model = OllamaLLM(model="tinyllama")
prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

def handle_conversation():
    while True:
        context = ""
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            print("Exiting the conversation.")
            break
        result = chain.invoke({"context": context, "question": user_input})
        print("Bot:", result)
        context += f"You: {user_input}\nBot: {result}\n"

if __name__ == "__main__":
    handle_conversation()