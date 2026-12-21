"""Load products from a CSV file."""

import csv
from pathlib import Path

from recsys.models import Product

REQUIRED_COLUMNS = {"product_id", "title", "category"}


def load_products(path: Path) -> list[Product]:
    """Read products from a CSV file with a header row."""
    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
        return [
            Product(
                product_id=row["product_id"],
                title=row["title"],
                category=row["category"],
                description=row.get("description") or "",
                price=float(row.get("price") or 0),
            )
            for row in reader
        ]
