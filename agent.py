import os
import sys
import json
from dotenv import load_dotenv
from groq import Groq, BadRequestError

load_dotenv()

client = Groq(api_key=os.environ["GROQ_API_KEY"])
MODEL = "openai/gpt-oss-120b"
MAX_ITERATIONS = 8  

BASE_DIR = "docs"  


def safe_path(rel_path):
    """Block path escapes like '../../etc/passwd'."""
    full = os.path.realpath(os.path.join(BASE_DIR, rel_path))
    if not full.startswith(os.path.realpath(BASE_DIR)):
        return None
    return full

def list_files():
    """Return all file paths under BASE_DIR (relative)."""
    result = []
    for root, _dirs, files in os.walk(BASE_DIR):
        for f in files:
            rel = os.path.relpath(os.path.join(root, f), BASE_DIR)
            result.append(rel)
    return "\n".join(result) if result else "(no files found)"

def read_file(path):
    """Return the text content of one file (first 4000 chars)."""
    full = safe_path(path)
    if full is None:
        return "ERROR: path is outside the allowed folder."
    try:
        with open(full, "r", encoding="utf-8", errors="ignore") as f:
            return f.read(4000)
    except FileNotFoundError:
        return f"ERROR: no such file: {path}"

def search_text(keyword):
    """Return every line in every file containing the keyword."""
    hits = []
    for rel in list_files().split("\n"):
        full = safe_path(rel)
        if full is None:
            continue
        try:
            with open(full, "r", encoding="utf-8", errors="ignore") as f:
                for num, line in enumerate(f, 1):
                    if keyword.lower() in line.lower():
                        hits.append(f"{rel}:{num}: {line.strip()}")
        except OSError:
            continue
    return "\n".join(hits[:50]) if hits else f"(no matches for '{keyword}')"


TOOL_FUNCTIONS = {
    "list_files": list_files,
    "read_file": read_file,
    "search_text": search_text,
}



TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List every file in the folder. Use this first to see what exists.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the full text content of one file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path of the file to read"}
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_text",
            "description": "Search all files for a keyword. Returns matching lines with file names.",
            "parameters": {
                "type": "object",
                "properties": {
                    "keyword": {"type": "string", "description": "The word or phrase to search for"}
                },
                "required": ["keyword"],
            },
        },
    },
]



def run_agent(question):
    messages = [
        {
            "role": "system",
            "content": (
                "You are FileAgent. Answer the user's question about the files "
                "in a folder. Use the tools to inspect files. When you have "
                "enough information, give a final answer in plain text."
            ),
        },
        {"role": "user", "content": question},
    ]

    for step in range(1, MAX_ITERATIONS + 1):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=TOOLS,           
                tool_choice="auto",    
            )
        except BadRequestError:
            print(f"  [step {step}] model produced a malformed tool call — retrying")
            continue
        msg = response.choices[0].message

        if not msg.tool_calls:
            return msg.content

        messages.append(msg)  
        for call in msg.tool_calls:
            name = call.function.name
            args = json.loads(call.function.arguments or "{}") or {}
            print(f"  [step {step}] agent calls {name}({args})")

            func = TOOL_FUNCTIONS.get(name)
            result = func(**args) if func else f"ERROR: unknown tool {name}"

            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": str(result),
            })

    return "Stopped: reached max iterations without a final answer."



def main():
    global BASE_DIR
    BASE_DIR = sys.argv[1] if len(sys.argv) > 1 else "."
    print(f"FileAgent ready. Folder: {os.path.realpath(BASE_DIR)}")
    print("Ask questions about the files (Ctrl+C to quit).\n")
    while True:
        question = input("You: ").strip()
        if not question:
            continue
        answer = run_agent(question)
        print(f"\nAgent: {answer}\n")

if __name__ == "__main__":
    main()