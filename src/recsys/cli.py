"""Command line interface: `recsys embed` and `recsys evaluate`."""

import argparse
import json
from collections.abc import Callable
from pathlib import Path

from recsys.baselines import popularity_recommender, random_recommender
from recsys.cache import CachedEmbedder
from recsys.data import load_products
from recsys.embedder import Embedder
from recsys.evaluate import evaluate, profile_recommender
from recsys.index import CosineIndex
from recsys.settings import Settings
from recsys.split import split_interactions
from recsys.synthetic import generate_interactions
from recsys.text import product_text


def embed_products(args: argparse.Namespace, make_embedder: Callable[..., Embedder]) -> None:
    settings = Settings.from_env()
    products = load_products(args.products or settings.data_dir / "products.csv")
    embedder = CachedEmbedder(
        make_embedder(settings.model_name, settings.batch_size),
        settings.model_name,
        settings.cache_dir,
    )
    vectors = embedder.embed([product_text(product) for product in products])
    output = {
        "model": settings.model_name,
        "product_ids": [product.product_id for product in products],
        "vectors": vectors,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output))
    print(f"Saved {len(vectors)} embeddings to {args.output}")


def evaluate_recommender(args: argparse.Namespace, make_embedder: Callable[..., Embedder]) -> None:
    settings = Settings.from_env()
    products = load_products(args.products or settings.data_dir / "products.csv")
    index = CosineIndex.from_file(args.embeddings)
    interactions = generate_interactions(
        products, n_users=args.users, per_user=args.per_user, seed=settings.seed
    )
    split = split_interactions(interactions, seed=settings.seed)
    recommenders = {
        "user profile": profile_recommender(index, split.train, args.k),
        "popularity": popularity_recommender(split.train, args.k),
        "random": random_recommender(
            [product.product_id for product in products], split.train, args.k, settings.seed
        ),
    }
    print(f"{args.users} synthetic users, test split, k={args.k}")
    for name, recommend in recommenders.items():
        print(name)
        for metric, value in evaluate(recommend, split.test, args.k).items():
            print(f"  {metric}: {value:.4f}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="recsys")
    commands = parser.add_subparsers(dest="command", required=True)
    embed = commands.add_parser("embed", help="build and save product embeddings")
    embed.add_argument(
        "--products", type=Path, help="products CSV, default <data_dir>/products.csv"
    )
    embed.add_argument("--output", type=Path, default=Path("embeddings.json"))
    embed.set_defaults(run=embed_products)
    score = commands.add_parser("evaluate", help="score the recommenders and baselines")
    score.add_argument("--embeddings", type=Path, default=Path("embeddings.json"))
    score.add_argument(
        "--products", type=Path, help="products CSV, default <data_dir>/products.csv"
    )
    score.add_argument("--users", type=int, default=100)
    score.add_argument("--per-user", type=int, default=20)
    score.add_argument("--k", type=int, default=10)
    score.set_defaults(run=evaluate_recommender)
    return parser


def main(argv: list[str] | None = None, make_embedder=Embedder.from_pretrained) -> None:
    args = build_parser().parse_args(argv)
    args.run(args, make_embedder)
