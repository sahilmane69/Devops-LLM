from contextlib import asynccontextmanager
from threading import Lock
from fastapi import FastAPI
from pydantic import BaseModel, Field
from inference import load_assistant, ask

lock = Lock()

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model, app.state.tokenizer = load_assistant()
    yield

app = FastAPI(title="OpsMind DevOps LLM", lifespan=lifespan)

class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)

@app.get("/health")
def health():
    return {"status": "ready"}

@app.post("/ask")
def answer(body: Question):
    # Serialize GPU generation to avoid uncontrolled concurrent GPU usage.
    with lock:
        result = ask(app.state.model, app.state.tokenizer, body.question)
    return {"answer": result, "model": "Qwen2.5-1.5B + OpsMind adapter"}
