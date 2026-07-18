"""Odoo 17 JSON-RPC client — used ONLY for money-moment lookups + lead writes.
Bulk catalog reads go through Pinecone, not here (keeps chat latency off Odoo).
Only instantiated/called when ODOO_API_KEY is configured (see tools.py)."""
import httpx
from typing import Any
from .config import get_settings

s = get_settings()


class Odoo:
    def __init__(self) -> None:
        self._url = f"{s.odoo_url}/jsonrpc"

    async def _execute(self, model: str, method: str, args: list,
                       kwargs: dict | None = None) -> Any:
        payload = {
            "jsonrpc": "2.0", "method": "call", "id": 1,
            "params": {
                "service": "object", "method": "execute_kw",
                "args": [s.odoo_db, s.odoo_uid, s.odoo_api_key,
                         model, method, args, kwargs or {}],
            },
        }
        async with httpx.AsyncClient(timeout=15) as c:
            r = await c.post(self._url, json=payload)
            r.raise_for_status()
            data = r.json()
            if "error" in data:
                msg = data["error"].get("data", {}).get("message", str(data["error"]))
                raise RuntimeError(f"Odoo error: {msg}")
            return data["result"]

    async def read_courses(self, ids: list[int], fields: list[str]) -> list[dict]:
        return await self._execute(s.odoo_course_model, "read", [ids], {"fields": fields})

    async def product_variant_id(self, template_id: int) -> int | None:
        """Cart/checkout needs product.product (variant), not product.template."""
        recs = await self._execute(
            "product.product", "search_read",
            [[["product_tmpl_id", "=", template_id]]],
            {"fields": ["id"], "limit": 1},
        )
        return recs[0]["id"] if recs else None

    async def create_lead(self, payload: dict) -> int:
        return await self._execute("crm.lead", "create", [payload])


odoo = Odoo()
