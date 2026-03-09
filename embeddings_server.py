from contextlib import asynccontextmanager
from typing import Any, List, Literal, Optional

import torch
from fastapi import FastAPI, HTTPException
from packaging import version
from pydantic import BaseModel, Field
import transformers
from transformers import AutoModel

MODEL_NAME = "jinaai/jina-embeddings-v4"
ALLOWED_TRUNCATE_DIMS = {128, 256, 512, 1024, 2048}

model = None
device = "cpu"


def normalize_embeddings(raw_embeddings: Any) -> List[List[float]]:
    """Normalize model output to List[List[float]] for JSON response."""
    if isinstance(raw_embeddings, torch.Tensor):
        normalized = raw_embeddings.detach().cpu().tolist()
    elif hasattr(raw_embeddings, "tolist"):
        normalized = raw_embeddings.tolist()
    else:
        normalized = raw_embeddings

    if not isinstance(normalized, list):
        raise TypeError(f"Unsupported embedding type: {type(raw_embeddings)}")

    # Handle a single vector returned as List[float].
    if not normalized or isinstance(normalized[0], (int, float)):
        return [normalized]

    output: List[List[float]] = []
    for emb in normalized:
        if isinstance(emb, torch.Tensor):
            output.append(emb.detach().cpu().tolist())
        elif hasattr(emb, "tolist"):
            output.append(emb.tolist())
        elif isinstance(emb, list):
            output.append(emb)
        else:
            raise TypeError(f"Unsupported inner embedding type: {type(emb)}")

    return output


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

    current_tf = version.parse(transformers.__version__)
    if current_tf.major >= 5:
        raise RuntimeError(
            "transformers>=5 is not compatible with jina-embeddings-v4 remote code yet. "
            "Install a 4.x version: pip install \"transformers>=4.52.0,<5\""
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    model = AutoModel.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        dtype=dtype,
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

        embeddings_list = normalize_embeddings(embeddings)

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
