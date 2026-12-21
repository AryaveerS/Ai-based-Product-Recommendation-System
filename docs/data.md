# Data format

This guide describes the data the project reads and generates.

## Product catalog

Products live in a CSV file with a header row. The sample catalog is `data/products.csv`
(200 products in 8 categories).

| Column | Required | Meaning |
|--------|----------|---------|
| `product_id` | yes | Unique id, for example `P0001` |
| `title` | yes | Short product name |
| `category` | yes | Category name, for example `electronics` |
| `description` | no | Free text, empty by default |
| `price` | no | Number of at least 0, `0` by default |

Load it with `recsys.data.load_products(path)`. It returns a list of `Product` objects and
raises `ValueError` with the file name and line for:

- an empty file or a missing required column
- a blank `product_id`, `title` or `category`
- a negative or non-numeric `price`
- a duplicate `product_id`

`recsys.text.product_text` builds one cleaned text field per product from its title, category
and description. Later steps embed this text.

## Interactions

An `Interaction` links a user to a product:

| Field | Meaning |
|-------|---------|
| `user_id` | Non-empty user id |
| `product_id` | Id of a product in the catalog |
| `kind` | One of `view`, `click`, `cart`, `purchase` (default `view`) |

There is no real interaction data yet. `recsys.synthetic.generate_interactions` creates
reproducible data: each user mostly picks products from one preferred category, and views are
more common than purchases. The same `seed` always gives the same result.

## Train, validation and test sets

`recsys.split.split_interactions` holds out part of every user's history:

- Defaults are 10% validation and 20% test, with the rest used for training.
- All interactions of one user and product pair go to the same set, so no pair appears in two
  sets. This prevents the model from seeing test pairs during training.
- A `seed` makes the split reproducible.

## Example

```python
from pathlib import Path

from recsys.data import load_products
from recsys.split import split_interactions
from recsys.synthetic import generate_interactions

products = load_products(Path("data/products.csv"))
interactions = generate_interactions(products, n_users=100, per_user=20, seed=42)
split = split_interactions(interactions)
print(len(split.train), len(split.validation), len(split.test))
```
