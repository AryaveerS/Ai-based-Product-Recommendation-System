"""Load products from a CSV file."""

import csv
from pathlib import Path

from recsys.models import Product

REQUIRED_COLUMNS = {"product_id", "title", "category"}


def load_products(path: Path) -> list[Product]:
    """Read products from a CSV file with a header row.

    Raises ValueError, naming the file and line, for a missing column,
    an invalid row or a duplicate product id.
    """
    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"{path} is empty")
        missing = REQUIRED_COLUMNS - set(reader.fieldnames)
        if missing:
            raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
        products = []
        seen = set()
        for row in reader:
            line = reader.line_num
            try:
                product = Product(
                    product_id=row["product_id"],
                    title=row["title"],
                    category=row["category"],
                    description=row.get("description") or "",
                    price=float(row.get("price") or 0),
                )
            except ValueError as error:
                raise ValueError(f"{path} line {line}: {error}") from error
            if product.product_id in seen:
                raise ValueError(f"{path} line {line}: duplicate product_id {product.product_id!r}")
            seen.add(product.product_id)
            products.append(product)
        return products
