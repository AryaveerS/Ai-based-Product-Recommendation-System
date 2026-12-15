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

## Contributing

Work happens in small pull requests, one logical change each. See [AGENTS.md](AGENTS.md) for the branch, commit and merge rules.
