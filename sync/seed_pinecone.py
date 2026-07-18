"""Seed Pinecone with the real Engosoft catalog (one-off, or re-run to refresh).

This is the quick path to turn on real semantic search without n8n. For the
production 6-hour Odoo->Pinecone sync, use sync/odoo_to_pinecone.n8n.json instead.

Prerequisites
-------------
1. A Pinecone index created as:  dimension = 3072,  metric = cosine
   (3072 = the size of OpenAI text-embedding-3-large vectors)
2. Env vars set (in .env or the shell):
       OPENAI_API_KEY      = sk-...
       PINECONE_API_KEY    = pc-...
       PINECONE_INDEX      = engosoft-courses      (your index name)
       PINECONE_NAMESPACE  = prod

Run (from the project root):
       python sync/seed_pinecone.py

Then set the same PINECONE_* vars on the app and it will use real vector search
instead of the built-in demo catalog.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import get_settings          # noqa: E402
from app.tools import CATALOG                 # noqa: E402

s = get_settings()


def main() -> None:
    if not s.openai_api_key:
        sys.exit("OPENAI_API_KEY is required (used to embed the courses).")
    if not s.pinecone_api_key:
        sys.exit("PINECONE_API_KEY is required.")

    from openai import OpenAI
    from pinecone import Pinecone

    oai = OpenAI(api_key=s.openai_api_key)
    index = Pinecone(api_key=s.pinecone_api_key).Index(s.pinecone_index)

    # one embedding per course (title + category + tags = good semantic signal)
    texts = [f"{c['title']}. {c['category']}. {c['tags']}" for c in CATALOG]
    print(f"Embedding {len(texts)} courses with {s.embed_model} ...")
    emb = oai.embeddings.create(model=s.embed_model, input=texts)

    vectors = []
    for c, e in zip(CATALOG, emb.data):
        vectors.append({
            "id": f"course_{c['course_id']}",
            "values": e.embedding,
            "metadata": {
                "course_id": c["course_id"],
                "title": c["title"],
                "slug": c["slug"],
                "url": c["url"],
                "thumbnail_url": c["thumbnail_url"],
                "category": c["category"],
                "rating": c["rating"],
                "price_display": c["price_display"] or "",
                "summary": c["tags"],
            },
        })

    index.upsert(vectors=vectors, namespace=s.pinecone_namespace)
    print(f"✓ Upserted {len(vectors)} courses to index "
          f"'{s.pinecone_index}' (namespace='{s.pinecone_namespace}').")
    print("Now set PINECONE_API_KEY / PINECONE_INDEX / PINECONE_NAMESPACE on the "
          "app to switch from demo catalog to real vector search.")


if __name__ == "__main__":
    main()
