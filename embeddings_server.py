from contextlib import asynccontextmanager
from typing import List, Literal, Optional

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModel

MODEL_NAME = "jinaai/jina-embeddings-v4"
ALLOWED_TRUNCATE_DIMS = {128, 256, 512, 1024, 2048}

model = None
device = "cpu"


class EmbedRequest(BaseModel):
    input: List[str] = Field(min_length=1)
    task: Literal["retrieval", "text-matching", "code"] = "retrieval"
    prompt_name: Optional[Literal["query", "passage"]] = "passage"
    truncate_dim: Optional[int] = None


class EmbedResponse(BaseModel):
    object: str = "list"
    model: str = "jina-embeddings-v4"
    data: List[dict]
    usage: dict


@asynccontextmanager
async def lifespan(_: FastAPI):
    global model, device
    print("Loading model... (first run may take several minutes)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    model = AutoModel.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        torch_dtype=dtype,
    )
    model.to(device)
    model.eval()
    print(f"Model loaded: {MODEL_NAME} on {device} ({dtype})")

    yield


app = FastAPI(title="Jina Embeddings v4 API", lifespan=lifespan)


@app.post("/v1/embeddings", response_model=EmbedResponse)
async def create_embeddings(req: EmbedRequest):
    global model
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet")

    if req.truncate_dim is not None and req.truncate_dim not in ALLOWED_TRUNCATE_DIMS:
        raise HTTPException(
            status_code=400,
            detail=f"truncate_dim must be one of {sorted(ALLOWED_TRUNCATE_DIMS)}",
        )

    if req.task in ("retrieval", "code") and req.prompt_name is None:
        raise HTTPException(
            status_code=400,
            detail="prompt_name is required for retrieval and code tasks",
        )

    try:
        kwargs = {
            "texts": req.input,
            "task": req.task,
        }
        if req.task in ("retrieval", "code"):
            kwargs["prompt_name"] = req.prompt_name
        if req.truncate_dim is not None:
            kwargs["truncate_dim"] = req.truncate_dim

        with torch.no_grad():
            embeddings = model.encode_text(**kwargs)

        # `encode_text` may return a tensor or ndarray.
        if isinstance(embeddings, torch.Tensor):
            embeddings_list = embeddings.detach().cpu().tolist()
        else:
            embeddings_list = embeddings.tolist()

        data = [
            {"object": "embedding", "index": i, "embedding": emb}
            for i, emb in enumerate(embeddings_list)
        ]

        # Rough token estimate to mimic OpenAI response shape.
        total_tokens = sum(len(text.split()) for text in req.input)

        return EmbedResponse(
            data=data,
            usage={"prompt_tokens": total_tokens, "total_tokens": total_tokens},
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/health")
async def health():
    return {
        "status": "ok" if model is not None else "loading",
        "device": device,
        "model": MODEL_NAME,
    }
