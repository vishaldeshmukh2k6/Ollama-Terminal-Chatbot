import requests
import json
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate


template = """
You are a helpful AI assistant. Use the conversation history and the file content or API data (if any) to answer the user's next message as accurately as possible.

Conversation history:
{context}

Below is the data loaded from the file or API (in JSON format):

{file_content}

User: {question}

Assistant:
"""


model = OllamaLLM(model="tinyllama")
prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model


def load_file(filename: str) -> str:
    try:
        with open(filename, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        print(f"Could not load file '{filename}': {e}")
        return ""


def save_file(filename: str, data: str):
    try:
        with open(filename, "w", encoding="utf-8") as f:
            f.write(data)
        print(f"File '{filename}' updated successfully.")
    except Exception as e:
        print(f"Could not update file '{filename}': {e}")


def load_data_from_api(api_url: str) -> str:
    try:
        response = requests.get(api_url)
        response.raise_for_status()
        data = response.json()  # Assumes JSON response from API
        pretty_data = json.dumps(data, indent=2)
        return pretty_data
    except Exception as e:
        print(f"Could not fetch data from API '{api_url}': {e}")
        return ""


def update_data_via_api(api_url: str, json_payload: dict) -> bool:
    try:
        response = requests.post(api_url, json=json_payload)
        response.raise_for_status()
        print("API updated successfully.")
        return True
    except Exception as e:
        print(f"API update error: {e}")
        return False


def handle_conversation():
    context = ""
    file_content = ""
    filename = ""

    api_data = ""
    api_endpoint = ""

    print("Welcome! Type 'exit' or 'quit' to exit the chat.\n")

    # Ask user which data source to load initially
    choice = ""
    while choice not in ["1", "2", "3", ""]:
        print("Choose data source to load at startup:")
        print("1. Load data from file")
        print("2. Load data from API")
        print("3. Load no data (start fresh)")
        choice = input("Enter choice (1/2/3) or press Enter to skip loading: ").strip()

    if choice == "1":
        filename = input("Enter filename to load as knowledge base: ").strip()
        if filename:
            file_content = load_file(filename)
            if file_content:
                print(f"File '{filename}' loaded into context.\n")
            else:
                print("File empty or could not be loaded.\n")

    elif choice == "2":
        api_endpoint = input("Enter API endpoint URL to load data from: ").strip()
        if api_endpoint:
            api_data = load_data_from_api(api_endpoint)
            if api_data:
                print(f"Data loaded from API '{api_endpoint}'.\n")
            else:
                print("Failed to load data from API.\n")

    else:
        print("Starting without loading any data.\n")

    print("You can type commands anytime during chat:")
    print("  /updatefile               - Update the loaded file content")
    print("  /loadapi <API_URL>        - Load data from API endpoint")
    print("  /updateapi <API_URL> <JSON_PAYLOAD> - Update data via API")
    print("  exit or quit              - To exit the chat\n")

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ["exit", "quit"]:
            print("Exiting the conversation.")
            break

        # Command: /updatefile
        if user_input.lower() == "/updatefile":
            if not filename:
                print("No file loaded to update.")
                continue
            print("Enter new content for the file (finish input with an empty line):")
            lines = []
            while True:
                line = input()
                if line == "":
                    break
                lines.append(line)
            new_content = "\n".join(lines)
            save_file(filename, new_content)
            file_content = new_content
            continue

        # Command: /loadapi <API_URL>
        if user_input.lower().startswith("/loadapi "):
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2:
                print("Usage: /loadapi <API_URL>")
                continue
            api_endpoint = parts[1]
            api_data = load_data_from_api(api_endpoint)
            if api_data:
                print(f"Data loaded from API '{api_endpoint}'.\n")
            else:
                print("Failed to load data from API.\n")
            continue

        # Command: /updateapi <API_URL> <JSON_PAYLOAD>
        if user_input.lower().startswith("/updateapi "):
            parts = user_input.split(maxsplit=2)
            if len(parts) < 3:
                print("Usage: /updateapi <API_URL> <JSON_PAYLOAD>")
                continue
            api_endpoint = parts[1]
            json_payload_str = parts[2]
            try:
                json_payload = json.loads(json_payload_str)
            except Exception as e:
                print(f"Invalid JSON payload: {e}")
                continue
            success = update_data_via_api(api_endpoint, json_payload)
            if success:
                # Optionally reload data after update
                api_data = load_data_from_api(api_endpoint)
            continue

        # Prepare combined content for prompt - API data preferred over file content
        combined_content = api_data if api_data else file_content

        # Limit conversation context size to last 4000 chars
        context_to_send = context[-4000:] if len(context) > 4000 else context

        try:
            result = chain.invoke({
                "context": context_to_send,
                "file_content": combined_content,
                "question": user_input
            })
        except Exception as e:
            print("Sorry, there was an error:", e)
            continue

        print("Bot:", result)
        context += f"User: {user_input}\nAssistant: {result}\n"


if __name__ == "__main__":
    handle_conversation()
