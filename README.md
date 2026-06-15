# Recommendation API

## Setup (first time)

```bash
chmod +x setup.sh run.sh
./setup.sh
```

## Run

```bash
./run.sh
```

Open http://127.0.0.1:8000/docs

**POST** `/recommend` — send JSON with `birthdate`, `gender`, `city` (and optional `country`, `top_k`). Returns `product_ids` and `count`. See `Documentation.ipynb`.

For technical / presentation details: **`DEVELOPER_GUIDE.md`** or open **`DEVELOPER_GUIDE.html`** in a browser (diagrams).
