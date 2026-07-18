"""LangGraph tools. Cards are captured out-of-band (contextvar) so the LLM can
stream natural text while structured course_cards are attached to the response
metadata — decouples card data from token generation (faster + reliable).

Two modes:
  * PROD  — Pinecone semantic search + live Odoo price / checkout / leads.
  * DEMO  — no Pinecone/Odoo creds: a REAL Engosoft catalog (scraped titles,
            prices, /shop URLs + product images) so the whole funnel is demo-able
            on Railway with only an OpenAI key (or no key at all in MOCK mode).
"""
import re
import json
import contextvars
from typing import Optional
from langchain_core.tools import tool

from .config import get_settings
from .schemas import CourseCard

s = get_settings()

# per-request card sink (set in main.py before each agent run)
CARD_SINK: contextvars.ContextVar[list] = contextvars.ContextVar("cards", default=[])

SHOP = "https://engosoft.com/shop"
# Product images are proxied through the app (same-origin) — robust vs hotlink/CORS
# and works even where the browser can't reach engosoft.com directly.
IMG = "/img/course/{id}"

# ---------------------------------------------------------------------------
# REAL Engosoft catalog (engineering training institute). Data pulled live from
# engosoft.com/shop — real titles, prices (EGP), /shop URLs and product images.
# In production this comes from Odoo -> Pinecone (sync/odoo_to_pinecone.n8n.json).
# tuple = (id, title_ar, category, price_egp|None, url_slug, tags)
# ---------------------------------------------------------------------------
_RAW = [
    # --- التصميم الداخلي والديكور ---
    (1093, "الرسم ثلاثي الأبعاد 3ds Max", "تصميم داخلي وديكور", 6250, "3ds-max-for-interior-design",
     "3ds max ماكس ثري دي 3d تصميم داخلي ديكور رندر render انتيريور"),
    (1095, "التصميم باستخدام الفوتوشوب", "تصميم داخلي وديكور", 3750, "photoshop-for-interior-design",
     "photoshop فوتوشوب تصميم معالجة صور جرافيك"),
    (1117, "التصميم الجرافيكي الاحترافي", "تصميم وجرافيك", 6250, "graphic-design-masterclass",
     "جرافيك graphic design تصميم لوجو logo هوية بصرية illustrator"),
    (1219, "أوتوديسك ريفيت المعماري", "معماري", 6250, "autodesk-revit-architecture",
     "revit ريفيت معماري architecture تصميم معمارى bim"),
    (1220, "الأنيميشن المعماري Lumion", "معماري", 3750, "lumion-program-for-architects",
     "lumion لوميون انيميشن رندر معماري 3d اظهار معمارى"),
    (1529, "الأوتوكاد للرسم الهندسي", "تصميم وهندسة", 3750, "autocad-for-interior-design",
     "autocad اوتوكاد اتوكاد رسم 2d هندسي مخططات"),
    (1815, "التصميم الداخلي باستخدام SketchUp", "تصميم داخلي وديكور", 5000, "interior-design-basics-using-sketchup",
     "sketchup سكتش اب تصميم داخلي ديكور 3d انتيريور"),
    (1851, "الذكاء الاصطناعي في التصميم الداخلي", "تصميم داخلي وديكور", 3750, "ai-tools-for-interior-design",
     "ai ذكاء اصطناعي تصميم داخلي midjourney انتيريور ديكور"),
    (2056, "الاحتراف في العمل الحر", "مهارات ومهنية", 1250, "the-freelance-masterclass",
     "freelance عمل حر فريلانس اونلاين دخل مهارات"),
    # --- الإدارة والسلامة ---
    (1109, "التهيئة لاختبار CFM (إدارة مرافق)", "إدارة وسلامة", 25000, "cfm-preparation-course",
     "cfm ادارة مرافق facility صيانة شهادة معتمد certified"),
    (1111, "التهيئة لاختبار PMP", "إدارة مشاريع", 6875, "pmp-preparation-course",
     "pmp ادارة مشاريع project management بروجكت شهادة معتمد مشروع pmi"),
    (2092, "التهيئة لاختبار PMP (الإصدار الثامن)", "إدارة مشاريع", 6900, "pmp-preparation-course-8th-edition",
     "pmp ادارة مشاريع project management الاصدار الثامن 8th"),
    (1112, "التخطيط والتحكم باستخدام بريمافيرا", "إدارة مشاريع", 5625, "management-primavera",
     "primavera بريمافيرا تخطيط planning جدولة مشاريع p6"),
    (1244, "OSHA — السلامة والصحة المهنية", "إدارة وسلامة", 8750, "occupational-safety-and-health-administration-osha",
     "osha سلامة safety مهنية امن صناعي صحة مهنية"),
    (1477, "تصميم المباني المستدامة LEED GA", "إدارة وسلامة", 10000, "sustainable-building-design-leed-ga",
     "leed استدامة مستدام green بيئة مبانى خضراء"),
    (2077, "محترف إدارة المرافق FMP", "إدارة وسلامة", 25000, "fmp-preparation-course",
     "fmp ادارة مرافق facility management صيانة شهادة"),
    # --- ميكانيكا ---
    (1223, "تصميم أنظمة التكييف HVAC", "ميكانيكا", 6250, "hvac-system-design",
     "hvac تكييف ميكانيكا تبريد mechanical تهويه"),
    (1224, "تصميم أنظمة مكافحة الحريق", "ميكانيكا", 5315, "firefighting-design-system",
     "حريق firefighting fire اطفاء ميكانيكا سلامة fire fighting"),
    (1226, "تصميم أنظمة الصرف والمياه", "ميكانيكا", None, "plumbing-systems-design",
     "plumbing صرف مياه سباكه ميكانيكا صحى"),
    (1250, "تصميم الأنابيب واللحام Piping", "ميكانيكا", 5000, "piping-design-welding-fabrication",
     "piping انابيب لحام welding ميكانيكا fabrication"),
    # --- كهرباء ---
    (1232, "التوزيع الكهربي", "كهرباء", 5000, "electrical-power-distribution",
     "كهرباء electrical توزيع power جهد لوحات"),
    (1252, "نظم إدارة المباني BMS", "كهرباء", None, "building-management-system-bms",
     "bms تحكم مبانى اتمته automation ذكيه"),
    (1230, "الإضاءة المتقدمة", "كهرباء", None, "lighting",
     "اضاءه lighting اناره كهرباء dialux"),
    # --- المدني والإنشائي ---
    (1238, "تحليل وتصميم المباني ETABS", "مدني وإنشائي", 5000, "analysis-and-design-of-buildings-using-etabs-course",
     "etabs انشائي structural مدني مبانى تحليل خرسانه"),
    (1236, "التحليل الإنشائي SAP 2000", "مدني وإنشائي", None, "structural-analysis-using-sap2000",
     "sap sap2000 انشائي structural تحليل مدني"),
    (1247, "تصميم الطرق Civil 3D", "مدني وإنشائي", None, "roadway-design-in-autodesk-civil-3d",
     "طرق road civil 3d مدني تصميم طرق"),
    (1259, "نظم المعلومات الجغرافية GIS", "مدني وإنشائي", None, "geographic-information-systems-spatial-analysis-using-arcgis-gis",
     "gis خرائط arcgis جغرافي مساحه spatial"),
    # --- BIM ---
    (1993, "الريفيت الإلكتروميكانيك MEP", "دورات BIM", None, "revit-mep",
     "revit ريفيت mep بيم bim الكتروميكانيك"),
    (2001, "الريفيت المعماري", "دورات BIM", None, "revit-architecture",
     "revit ريفيت معماري bim بيم architecture"),
    (2000, "الريفيت الإنشائي", "دورات BIM", None, "revit-structure",
     "revit ريفيت انشائي structure bim بيم"),
    (2102, "أساسيات BIM الإنشائي", "دورات BIM", None, "bim-fundamental-structure",
     "bim بيم انشائي structure اساسيات"),
]


def _price_display(p: Optional[int]) -> Optional[str]:
    return f"{p:,} ج.م" if p else None


CATALOG = [{
    "course_id": cid, "title": title, "category": cat,
    "price_display": _price_display(price),
    "slug": slug, "url": f"{SHOP}/{slug}-{cid}",
    "thumbnail_url": IMG.format(id=cid),
    "rating": round(4.5 + (cid % 5) * 0.1, 1),   # demo look (real ratings come from Odoo reviews)
    "tags": tags,
} for (cid, title, cat, price, slug, tags) in _RAW]

_BY_ID = {c["course_id"]: c for c in CATALOG}
# hand-picked spread shown when a query matches nothing
_BEST = [1109, 1111, 1093, 1223, 1219, 1238]


# ---- Arabic-tolerant matching ---------------------------------------------
_DIAC = re.compile(r"[ؗ-ًؚ-ْٰـ]")


def _norm(t: str) -> str:
    t = (t or "").lower()
    t = _DIAC.sub("", t)
    for a, b in (("أ", "ا"), ("إ", "ا"), ("آ", "ا"), ("ة", "ه"),
                 ("ى", "ي"), ("ؤ", "و"), ("ئ", "ي")):
        t = t.replace(a, b)
    return t


def _demo_search(query: str, top_k: int) -> list[dict]:
    terms = [w for w in _norm(query).replace(",", " ").split() if len(w) > 1]
    scored = []
    for c in CATALOG:
        hay = _norm(c["title"] + " " + c["category"] + " " + c["tags"])
        score = sum(3 if t in _norm(c["title"]) else hay.count(t) for t in terms)
        scored.append((score, c))
    scored.sort(key=lambda x: x[0], reverse=True)
    ranked = [c for sc, c in scored if sc > 0]
    if not ranked:
        ranked = [_BY_ID[i] for i in _BEST]
    elif len(ranked) > 1:
        # keep results coherent: same-category-as-top first
        top_cat = ranked[0]["category"]
        ranked = ([c for c in ranked if c["category"] == top_cat]
                  + [c for c in ranked if c["category"] != top_cat])
    return ranked[:top_k]


def _card(md: dict) -> dict:
    return CourseCard(
        course_id=md.get("course_id"),
        title=md.get("title", ""), slug=md.get("slug", ""),
        url=md.get("url") or f"{SHOP}/{md.get('slug','')}",
        category=md.get("category"),
        thumbnail_url=md.get("thumbnail_url"),
        rating=md.get("rating"),
        price_display=md.get("price_display"),
        checkout_url=md.get("url"),
    ).model_dump()


def demo_recommend(query: str, top_k: int = 3) -> list[dict]:
    """Card list for the MOCK (no-LLM) path — real courses, real /shop links."""
    return [_card(md) for md in _demo_search(query, top_k)]


# ---- lazy external clients (only built when creds exist) ----
_oai = None
_pc_index = None


def _openai():
    global _oai
    if _oai is None:
        from openai import AsyncOpenAI
        _oai = AsyncOpenAI(api_key=s.openai_api_key)
    return _oai


def _pinecone_index():
    global _pc_index
    if _pc_index is None:
        from pinecone import Pinecone
        _pc_index = Pinecone(api_key=s.pinecone_api_key).Index(s.pinecone_index)
    return _pc_index


async def _embed(text: str) -> list[float]:
    r = await _openai().embeddings.create(model=s.embed_model, input=text)
    return r.data[0].embedding


@tool
async def search_courses(query: str, top_k: int = 3) -> str:
    """Semantic search over the Engosoft engineering-course catalog.
    Use for any 'recommend / find / do you have' request. Returns matching
    courses with title, category, price, and /shop URL. Never invent courses."""
    if s.has_pinecone:
        vec = await _embed(query)
        res = _pinecone_index().query(vector=vec, top_k=top_k,
                                      namespace=s.pinecone_namespace, include_metadata=True)
        raw = [dict(m.get("metadata", {}) or {}) for m in res.get("matches", [])]
    else:
        raw = _demo_search(query, top_k)

    cards, brief = [], []
    for md in raw:
        card = _card(md)
        cards.append(card)
        brief.append({"title": card["title"], "category": card.get("category"),
                      "price": card.get("price_display"), "slug": card["slug"]})
    CARD_SINK.get().extend(cards)   # surface to metadata.course_cards
    return json.dumps(brief, ensure_ascii=False)


@tool
async def get_course_live(course_id: int) -> str:
    """Fetch REAL-TIME price + availability for a specific course.
    Call this at the money-moment (before checkout) — do not trust cached price."""
    if not s.has_odoo:
        c = _BY_ID.get(course_id)
        return json.dumps({"course_id": course_id,
                           "title": c["title"] if c else "Course",
                           "price_display": c["price_display"] if c else None,
                           "url": c["url"] if c else SHOP,
                           "available": True, "note": "demo"}, ensure_ascii=False)
    from .odoo import odoo
    try:
        recs = await odoo.read_courses(
            [course_id], ["name", "list_price", "currency_id", "sale_ok"])
    except Exception as e:  # noqa: BLE001
        return json.dumps({"error": str(e)})
    if not recs:
        return json.dumps({"error": "not_found"})
    r = recs[0]
    cur = r["currency_id"][1] if isinstance(r.get("currency_id"), list) else "EGP"
    return json.dumps({"course_id": course_id, "title": r["name"],
                       "price": r["list_price"], "currency": cur,
                       "available": bool(r.get("sale_ok"))}, ensure_ascii=False)


@tool
async def build_checkout_link(course_id: int) -> str:
    """Build the link to a course's page / checkout and attach it to the card."""
    if not s.has_odoo:
        c = _BY_ID.get(course_id)
        url = c["url"] if c else SHOP
    else:
        from .odoo import odoo
        variant = await odoo.product_variant_id(course_id)
        if not variant:
            return json.dumps({"error": "variant_not_found"})
        url = (f"{s.shop_base}/shop/cart/update"
               f"?product_id={variant}&add_qty=1&express=1")
    for c in CARD_SINK.get():
        if c.get("course_id") == course_id:
            c["checkout_url"] = url
    return json.dumps({"checkout_url": url}, ensure_ascii=False)


@tool
async def create_lead(name: str, phone: Optional[str] = None,
                      email: Optional[str] = None,
                      course_interest: Optional[str] = None,
                      notes: Optional[str] = None) -> str:
    """Create a CRM lead assigned to the sales advisor (Majid).
    Call once per session when the user hesitates or asks for a human."""
    if not s.has_odoo:
        return json.dumps({"lead_id": 0, "assigned_to": s.sales_advisor_id, "note": "demo"})
    from .odoo import odoo
    payload = {
        "name": f"[{s.bot_name}] {course_interest or 'Course inquiry'} — {name}",
        "contact_name": name, "type": "lead",
        "user_id": s.sales_advisor_id,
        "description": notes or "", "phone": phone or "", "email_from": email or "",
    }
    try:
        lead_id = await odoo.create_lead(payload)
    except Exception as e:  # noqa: BLE001
        return json.dumps({"error": str(e)})
    return json.dumps({"lead_id": lead_id, "assigned_to": s.sales_advisor_id})


@tool
async def escalate_to_chatwoot(session_id: str, summary: str,
                               contact: Optional[str] = None) -> str:
    """Hand a hot/hesitant conversation to a human via Chatwoot (HITL)."""
    if not s.chatwoot_api_token:
        return json.dumps({"status": "chatwoot_not_configured", "note": "demo"})
    import httpx
    base = f"{s.chatwoot_url}/api/v1/accounts/{s.chatwoot_account_id}"
    hdr = {"api_access_token": s.chatwoot_api_token}
    async with httpx.AsyncClient(timeout=15) as c:
        src = await c.post(f"{base}/inboxes/{s.chatwoot_inbox_id}/contacts",
                           headers=hdr, json={"name": contact or session_id})
        cid = src.json().get("payload", {}).get("contact", {}).get("id")
        conv = await c.post(f"{base}/conversations", headers=hdr, json={
            "source_id": session_id, "inbox_id": s.chatwoot_inbox_id,
            "contact_id": cid,
            "additional_attributes": {"majed_summary": summary}})
    return json.dumps({"status": "escalated",
                       "conversation": conv.json().get("id")})


def all_course_cards() -> list[dict]:
    """Full catalog as card dicts — used by the demo Engosoft site's course grid."""
    return [_card(c) for c in CATALOG]


def categories() -> list[str]:
    seen = []
    for c in CATALOG:
        if c["category"] not in seen:
            seen.append(c["category"])
    return seen


TOOLS = [search_courses, get_course_live, build_checkout_link,
         create_lead, escalate_to_chatwoot]
