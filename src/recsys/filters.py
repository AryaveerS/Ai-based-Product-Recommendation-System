"""Category and price filters for recommendations."""

from dataclasses import dataclass

from recsys.models import Product


@dataclass(frozen=True)
class ProductFilter:
    """Keep products in the given categories and inside the price range (inclusive)."""

    categories: frozenset[str] | None = None
    min_price: float | None = None
    max_price: float | None = None

    def __post_init__(self):
        if None not in (self.min_price, self.max_price) and self.min_price > self.max_price:
            raise ValueError("min_price must not be greater than max_price")

    def matches(self, product: Product) -> bool:
        if self.categories is not None and product.category not in self.categories:
            return False
        if self.min_price is not None and product.price < self.min_price:
            return False
        return self.max_price is None or product.price <= self.max_price

    def allowed_ids(self, products: list[Product]) -> set[str]:
        """Ids of the matching products, to pass as `allowed` when searching."""
        return {product.product_id for product in products if self.matches(product)}
