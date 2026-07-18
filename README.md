# ماجد (Majed) — Engosoft AI Course Advisor

Sales-capable, page-aware course assistant for Engosoft. A standalone
**FastAPI + LangGraph** agent (the "bot brain") — it runs **outside Odoo** and
only calls Odoo at the money-moment for live price / checkout / leads.

> Companion to the Odoo module `ai_user_context_webhook` (repo
> `engo-website-snippets`), which injects the chat **widget** into the Odoo
> website and feeds trainee context. This repo is a candidate replacement for
> the **bot brain** (an alternative to Botpress).

## Try it in 30 seconds (no keys needed)

```bash
python -m venv .venv && . .venv/Scripts/activate   # (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8080
# open http://localhost:8080  → full chat UI in DEMO/MOCK mode
```

With **no** `OPENAI_API_KEY`, the app runs in **MOCK mode**: the UI, streaming,
course cards, and checkout buttons all work using a built-in demo catalog — no
external calls. Add a key to switch to the **real** LangGraph agent.

## Architecture

```
 SOURCE OF TRUTH                HOT READ LAYER                 CHAT RUNTIME
┌──────────────┐  n8n sync   ┌──────────────┐   semantic   ┌────────────────────┐
│  Odoo 17     │  (6h + on   │  Pinecone    │◄────────────►│ LangGraph agent     │
│ product.tmpl │  write)     │  (vectors +  │   top-k      │ (create_react_agent)│
│  crm.lead    │────────────►│   metadata)  │              │  + memory (PG/RAM)  │
└──────┬───────┘             └──────────────┘              └─────────┬──────────┘
       │  live point-lookup (price/seats) ONLY at money-moment       │  SSE stream
       └────────────────────────────────────────────────────────────┘  → widget
```

Every external dependency is **optional** and degrades to a demo stand-in:

| Dependency | If set | If empty (demo) |
|---|---|---|
| `OPENAI_API_KEY` | real LangGraph agent | MOCK scripted replies |
| `PINECONE_API_KEY` | vector catalog search | built-in `DEMO_CATALOG` |
| `ODOO_API_KEY` | live price / checkout / CRM lead | synthetic demo values |
| `DATABASE_URL` | Postgres memory (persists) | in-memory (resets on restart) |

## Layout

```
app/
  main.py       FastAPI: guest auth, SSE chat, /health, serves the UI
  agent.py      LangGraph ReAct agent (Postgres OR in-memory memory)
  tools.py      search_courses / get_course_live / build_checkout_link / lead / chatwoot
  odoo.py       Odoo 17 JSON-RPC client (money-moment only)
  config.py     env-driven settings (Pinecone/Odoo/Postgres all optional)
  prompts.py    system prompt (bilingual AR/EN sales funnel)
  schemas.py    request + card models
  static/index.html   the demo chat UI (mobile-first, RTL)
sync/odoo_to_pinecone.n8n.json   n8n workflow: Odoo -> embeddings -> Pinecone
Dockerfile / railway.json        Railway deploy (binds $PORT, /health check)
```

## Deploy to Railway

1. Push this repo to GitHub (e.g. `EyadSofian/Majed-v2`).
2. Railway → **New Project → Deploy from GitHub repo** → pick the repo.
   Railway auto-detects the `Dockerfile` and `railway.json`.
3. **Variables** tab — the minimum for a live demo:
   ```
   OPENAI_API_KEY = sk-...            # a model your key can access
   AGENT_MODEL    = gpt-4o-mini       # cheap + widely available for a demo
   JWT_SECRET     = <long random>
   ```
   Optional, to persist chat memory: add a **Postgres** plugin, then set
   `DATABASE_URL = ${{Postgres.DATABASE_URL}}`.
   Optional real data: `PINECONE_API_KEY`, `ODOO_API_KEY` (+ its group).
   Do **not** set `PORT` — Railway injects it.
4. Deploy → open the generated URL → the chat UI is at `/`, health at `/health`.

### API (same shape the Odoo widget expects)

```bash
TOKEN=$(curl -s -XPOST $URL/api/v1/user/guest-session/create/ | python -c "import sys,json;print(json.load(sys.stdin)['data']['guest_token'])")
curl -N -XPOST $URL/api/v1/ai-chat/chat/ \
  -H "X-Guest-Token: $TOKEN" -H "Content-Type: application/json" \
  -d '{"message":"عايز اتعلم Power BI","fahem_session_id":"s_test","language":"auto"}'
```

## Before wiring to real Engosoft data — confirm 3 things

1. **Odoo course model**: assumes courses are `product.template` (eCommerce). If
   they live in eLearning (`slide.channel`), set `ODOO_COURSE_MODEL` and adjust
   fields in `tools.get_course_live` + the sync Code node.
2. **Express checkout URL**: `/shop/cart/update?product_id=..&add_qty=1&express=1`
   depends on your eCommerce config; else fall back to the product `website_url`.
3. **Pinecone index**: create it `dim=3072, metric=cosine`; put the index host
   into the sync workflow `Config.PINECONE_HOST` and add an `httpHeaderAuth`
   cred (header `Api-Key`). Then run `sync/odoo_to_pinecone.n8n.json`.

## Models

`AGENT_MODEL` / `ROUTER_MODEL` / `EMBED_MODEL` are env-driven — set them to
models your OpenAI account actually has. `gpt-4o-mini` is a safe, cheap default
for a demo; the big system prompt is identical every turn, so **prompt caching**
is the main cost lever at scale.
