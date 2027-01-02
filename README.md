# AI-Based Product Recommendation System

A product recommender built on NLP. Products are turned into transformer embeddings (HuggingFace sentence-transformers), similar items are found with cosine similarity, and a PyTorch model is trained on user interactions to personalize the results.

## Status

Early development. The repository currently holds project setup only. The planned pieces are:

- Data loading and validation for products and user interactions
- Text preprocessing and feature engineering
- Embedding generation with a disk cache
- Content-based recommendations and free-text search
- Ranking metrics and baselines for evaluation
- A PyTorch two-tower model trained on interactions
- A CLI and a small FastAPI service

## Stack

Python, sentence-transformers, PyTorch, pandas, FastAPI, pytest.

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
pre-commit install
```

Embedding with a real model needs the extra: `pip install -e ".[embeddings]"`. Tests use a fake model and do not need it.

Build product embeddings with `recsys embed --output embeddings.json` (needs the `embeddings` extra; the model name and batch size come from `RECSYS_MODEL_NAME` and `RECSYS_BATCH_SIZE`; the device is picked automatically: CUDA, then Apple MPS, then CPU).

Compare the user profile recommender with a popularity and a random baseline on synthetic data with `recsys evaluate --embeddings embeddings.json`. It prints precision, recall, MAP and NDCG at k on the held-out test split.

## Documentation

- [Data format](docs/data.md): catalog CSV, interactions and the train/validation/test split
- [Evaluation results](docs/results.md): the user profile recommender against the popularity and random baselines

## CI

GitHub Actions runs ruff and pytest on every push to `main` and on every pull request, with Python 3.11 and 3.12.

## Contributing

Work happens in small pull requests, one logical change each. See [AGENTS.md](AGENTS.md) for the branch, commit and merge rules.
