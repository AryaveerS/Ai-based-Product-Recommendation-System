"""Core data classes: products and user interactions."""

from dataclasses import dataclass

INTERACTION_KINDS = ("view", "click", "cart", "purchase")


@dataclass(frozen=True)
class Product:
    product_id: str
    title: str
    category: str
    description: str = ""
    price: float = 0.0

    def __post_init__(self):
        if not self.product_id.strip():
            raise ValueError("product_id must not be empty")
        if not self.title.strip():
            raise ValueError("title must not be empty")
        if not self.category.strip():
            raise ValueError("category must not be empty")
        if self.price < 0:
            raise ValueError("price must not be negative")

    @property
    def text(self) -> str:
        """Text used to embed the product."""
        return " ".join(part for part in (self.title, self.description) if part)


@dataclass(frozen=True)
class Interaction:
    user_id: str
    product_id: str
    kind: str = "view"

    def __post_init__(self):
        if not self.user_id.strip():
            raise ValueError("user_id must not be empty")
        if not self.product_id.strip():
            raise ValueError("product_id must not be empty")
        if self.kind not in INTERACTION_KINDS:
            raise ValueError(f"kind must be one of {INTERACTION_KINDS}, got {self.kind!r}")
