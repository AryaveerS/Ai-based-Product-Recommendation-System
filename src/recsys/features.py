"""Numeric product features: category one-hot and normalized price."""

from recsys.models import Product


class ProductFeatureEncoder:
    """Encode products as a category one-hot vector followed by a min-max scaled price."""

    def __init__(self):
        self.categories: list[str] = []
        self.min_price = 0.0
        self.max_price = 0.0

    def fit(self, products: list[Product]) -> "ProductFeatureEncoder":
        if not products:
            raise ValueError("products must not be empty")
        self.categories = sorted({p.category for p in products})
        prices = [p.price for p in products]
        self.min_price, self.max_price = min(prices), max(prices)
        return self

    def transform(self, products: list[Product]) -> list[list[float]]:
        """Unknown categories encode as all zeros and prices are clipped to [0, 1]."""
        if not self.categories:
            raise ValueError("encoder is not fitted")
        return [self._encode(product) for product in products]

    def fit_transform(self, products: list[Product]) -> list[list[float]]:
        return self.fit(products).transform(products)

    def _encode(self, product: Product) -> list[float]:
        one_hot = [1.0 if product.category == name else 0.0 for name in self.categories]
        return [*one_hot, self._scale_price(product.price)]

    def _scale_price(self, price: float) -> float:
        span = self.max_price - self.min_price
        if span == 0:
            return 0.0
        return min(max((price - self.min_price) / span, 0.0), 1.0)
