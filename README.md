# Jina Embeddings v4 FastAPI Server

OpenAI-compatible `/v1/embeddings` endpoint backed by `jinaai/jina-embeddings-v4`.

## 1) Install

```bash
python -m venv .venv
. .venv/Scripts/activate
pip install -r requirements.txt
```

Optional (GPU speed-up, Linux only in many environments):

```bash
pip install flash-attn --no-build-isolation
```

If you already installed `transformers==5.x`, downgrade to a compatible release:

```bash
pip install --upgrade --force-reinstall "transformers>=4.52.0,<5"
```

## 2) Run

```bash
uvicorn embeddings_server:app --host 0.0.0.0 --port 8080
```

First startup downloads the model from Hugging Face (~7-8GB).

## 3) Test

```bash
curl -X POST http://localhost:8080/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{
    "input": ["Hello world", "How are you?"],
    "task": "text-matching"
  }'
```

## Request fields

- `input`: array of strings (required)
- `task`: `retrieval` | `text-matching` | `code` (default `retrieval`)
- `prompt_name`: `query` | `passage` (used for `retrieval` and `code`)
- `truncate_dim`: `128 | 256 | 512 | 1024 | 2048` (optional)

## Endpoints

- `POST /v1/embeddings`
- `GET /health`

## Troubleshooting

- `ImportError: ... requests`:

```bash
pip install requests
```

- `ImportError: cannot import name 'SlidingWindowCache'`:

```bash
pip install --upgrade --force-reinstall "transformers>=4.52.0,<5"
```

- `WinError 10048` / port already in use:

```bash
uvicorn embeddings_server:app --host 0.0.0.0 --port 8081
```
