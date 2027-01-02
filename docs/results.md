# Evaluation results

Scores on the held-out test split of the synthetic interactions (100 users, 20 interactions each, seed 42), with k=10. Higher is better.

| Recommender | precision@10 | recall@10 | map@10 | ndcg@10 |
|---|---|---|---|---|
| user profile | 0.1410 | 0.4575 | 0.1766 | 0.3099 |
| popularity | 0.0180 | 0.0575 | 0.0238 | 0.0445 |
| random | 0.0190 | 0.0617 | 0.0218 | 0.0416 |

## What these numbers are

The user profile row uses category and price feature vectors (`ProductFeatureEncoder`), not a transformer model, because the model could not be downloaded when this table was made. The scores for the all-MiniLM-L6-v2 embeddings are not measured yet and will be added here once they are.

The interactions are synthetic, so the gap between the user profile and the baselines shows the pipeline works. It does not predict results on real shoppers.

## Reproduce

```python
import json

from recsys.data import load_products
from recsys.features import ProductFeatureEncoder

products = load_products("data/products.csv")
vectors = ProductFeatureEncoder().fit_transform(products)
with open("features.json", "w") as file:
    json.dump(
        {
            "model": "category-price-features",
            "product_ids": [product.product_id for product in products],
            "vectors": vectors,
        },
        file,
    )
```

Then run `recsys evaluate --embeddings features.json --k 10`.
