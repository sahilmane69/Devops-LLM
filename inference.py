from peft import PeftModel
from common import get_tokenizer, load_base, generate_answer
from prepare_data import SYSTEM
from pathlib import Path
from huggingface_hub import snapshot_download

adapter = "artifacts/adapter"

if not Path(adapter).is_dir():
    adapter = snapshot_download(
        repo_id="whosaiman/OpsMind-DevOps-LLM"
    )

def load_assistant():
    adapter = "artifacts/adapter"
    tokenizer = get_tokenizer(adapter)
    base = load_base()
    model = PeftModel.from_pretrained(base, adapter)
    model.eval()
    return model, tokenizer

def ask(model, tokenizer, question):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]
    return generate_answer(model, tokenizer, messages)

if __name__ == "__main__":
    model, tokenizer = load_assistant()
    print("OpsMind ready. Type exit to quit.")
    while True:
        question = input("\nDevOps question: ").strip()
        if question.lower() == "exit":
            break
        if question:
            print("\nOpsMind:", ask(model, tokenizer, question))
