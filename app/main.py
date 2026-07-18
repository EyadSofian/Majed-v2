import asyncio
import json
import time
import uuid
import jwt
from collections import defaultdict
from pathlib import Path

import httpx
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import HumanMessage

from .config import get_settings
from .schemas import ChatRequest
from .agent import lifespan_agent, get_graph
from .tools import CARD_SINK, demo_recommend, all_course_cards, categories

s = get_settings()
app = FastAPI(title=f"{s.bot_name} — Engosoft AI Advisor",
              lifespan=lambda app: lifespan_agent())
app.add_middleware(CORSMiddleware, allow_origins=s.cors_list,
                   allow_methods=["*"], allow_headers=["*"])

_STATIC = Path(__file__).parent / "static"
if _STATIC.exists():
    app.mount("/static", StaticFiles(directory=str(_STATIC)), name="static")

# --- naive per-token rate limit (swap for Redis in prod) — closes Fahym's gap ---
_hits: dict[str, list[float]] = defaultdict(list)


def _rate_ok(token: str) -> bool:
    now = time.time()
    _hits[token] = [t for t in _hits[token] if now - t < 60]
    if len(_hits[token]) >= s.guest_rate_per_min:
        return False
    _hits[token].append(now)
    return True


def _guest_token() -> str:
    return jwt.encode({"sub": f"guest_{uuid.uuid4()}", "role": "guest",
                       "iat": int(time.time())}, s.jwt_secret, algorithm="HS256")


def _verify(token: str | None) -> dict:
    if not token:
        raise HTTPException(401, "guest token required")
    try:
        return jwt.decode(token, s.jwt_secret, algorithms=["HS256"])
    except Exception:  # noqa: BLE001
        raise HTTPException(401, "invalid token")


def _ev(kind: str, payload: dict) -> str:
    return f"data: {json.dumps({'type': kind, **payload}, ensure_ascii=False)}\n\n"


# --------------------------------------------------------------------------- #
#  Pages / health
# --------------------------------------------------------------------------- #
@app.get("/")
async def root():
    idx = _STATIC / "index.html"
    if idx.exists():
        return FileResponse(str(idx))
    return JSONResponse({"status": "ok", "service": s.bot_name, "ui": "missing"})


@app.get("/health")
async def health():
    return {"status": "ok", "bot": s.bot_name,
            "mode": "mock" if s.use_mock else "live",
            "has_openai": bool(s.openai_api_key),
            "has_pinecone": s.has_pinecone, "has_odoo": s.has_odoo,
            "memory": "postgres" if s.database_url else "in-memory"}


# --- image proxy (same-origin course thumbnails + logo) --------------------
_ENGO_IMG = "https://engosoft.com/web/image/product.template/{id}/image_512"
_LOGO_URL = "https://engosoft.com/custom_modern_navbar/static/src/img/Engosoft_logo.png"
_img_cache: dict[str, tuple[bytes, str]] = {}


async def _proxy_image(key: str, url: str) -> Response:
    if key not in _img_cache:
        try:
            async with httpx.AsyncClient(timeout=10, follow_redirects=True) as c:
                r = await c.get(url)
            r.raise_for_status()
            _img_cache[key] = (r.content, r.headers.get("content-type", "image/webp"))
        except Exception:  # noqa: BLE001
            return Response(status_code=502)
    body, ct = _img_cache[key]
    return Response(content=body, media_type=ct,
                    headers={"Cache-Control": "public, max-age=86400"})


@app.get("/img/course/{course_id}")
async def course_img(course_id: int):
    return await _proxy_image(f"c{course_id}", _ENGO_IMG.format(id=course_id))


@app.get("/img/logo")
async def logo_img():
    return await _proxy_image("logo", _LOGO_URL)


# --------------------------------------------------------------------------- #
#  Guest auth
# --------------------------------------------------------------------------- #
@app.get("/api/v1/courses")
async def courses():
    """Full Engosoft catalog for the demo site's course grid."""
    return {"status": "ok", "categories": categories(), "data": all_course_cards()}


@app.post("/api/v1/user/guest-session/create/")
async def guest_session():
    return {"status": "ok", "data": {"guest_token": _guest_token()}}


# --------------------------------------------------------------------------- #
#  Chat (SSE)
# --------------------------------------------------------------------------- #
async def _mock_sse(message: str):
    """Scripted reply for the no-key demo — streams text + real Engosoft cards."""
    cards = demo_recommend(message, 3)
    cat = (cards[0].get("category") if cards else None)
    if cat:
        intro = f"تمام 👌 في مجال «{cat}» دي أنسب كورسات ليك في انجوسوفت:"
    else:
        intro = ("أهلاً بيك 👋 أنا ماجد. قولّي بتدوّر على إيه — تصميم داخلي، ميكانيكا، "
                 "إدارة مشاريع، مدني، كهرباء، ولا BIM — وأرشّحلك الكورس المناسب.")
    for w in intro.split(" "):
        yield _ev("token", {"content": w + " "})
        await asyncio.sleep(0.018)
    if cards:
        yield _ev("cards", {"course_cards": cards})
        for w in "\n\nتحب أعرفك تفاصيل أكتر عن أي كورس، ولا أرشّحلك مسار متكامل؟".split(" "):
            yield _ev("token", {"content": w + " "})
            await asyncio.sleep(0.018)
    yield _ev("done", {"mode": "mock"})


@app.post("/api/v1/ai-chat/chat/")
async def chat(req: ChatRequest, x_guest_token: str | None = Header(default=None)):
    claims = _verify(x_guest_token)
    if not _rate_ok(claims["sub"]):
        raise HTTPException(429, "rate limit")

    ctx = req.message
    if req.page_type:
        ctx += f"\n\n[context] page={req.page_type} slug={req.slug or ''}"

    async def sse():
        # No OpenAI key (or MOCK_LLM=1) -> scripted demo, no external calls.
        if s.use_mock:
            async for ev in _mock_sse(req.message):
                yield ev
            return

        graph = get_graph()
        thread = {"configurable": {"thread_id": req.session_id}}
        token = CARD_SINK.set([])            # fresh card sink per turn
        try:
            async for chunk, meta in graph.astream(
                {"messages": [HumanMessage(content=ctx)]},
                thread, stream_mode="messages",
            ):
                if getattr(chunk, "content", "") and meta.get("langgraph_node") == "agent":
                    yield _ev("token", {"content": chunk.content})
            cards = CARD_SINK.get()
            if cards:
                yield _ev("cards", {"course_cards": cards})
            yield _ev("done", {})
        except Exception as e:  # noqa: BLE001 — surface errors to the widget, don't hang
            yield _ev("error", {"message": str(e)})
            yield _ev("done", {})
        finally:
            CARD_SINK.reset(token)

    return StreamingResponse(sse(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache",
                                      "X-Accel-Buffering": "no"})


@app.get("/api/v1/ai-chat/history/{session_id}/")
async def history(session_id: str, x_guest_token: str | None = Header(default=None)):
    _verify(x_guest_token)
    if s.use_mock:
        return JSONResponse({"status": "ok", "data": []})
    graph = get_graph()
    state = await graph.aget_state({"configurable": {"thread_id": session_id}})
    msgs = state.values.get("messages", []) if state else []
    out = [{"role": getattr(m, "type", "?"), "content": m.content}
           for m in msgs if getattr(m, "content", "")]
    return JSONResponse({"status": "ok", "data": out})
