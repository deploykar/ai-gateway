"""Cloudflare Vectorize: the vector store behind an AI card (/v1/vectors), through Cloudflare's REST API.

One index per AI card, named {VECTORIZE_PREFIX}{card id} ("dk-" on prod, "dev-" on dev: one Cloudflare account
holds both), created on the card's first upsert with the size of the card's embedding model. Customers never
see Cloudflare: errors become our own codes, index names and Cloudflare's ids never leave the gateway.

Writes are applied by Cloudflare after they are accepted (its mutation queue): usually within a minute; a new
index's first writes took ~2.5 minutes when tested (2026-12-05). A query without a namespace searches every
namespace of the index; with one, only that namespace.
"""

import json
import logging

import httpx

from app.errors import GatewayError

log = logging.getLogger("ai-gateway")


def _vector_error(status: int, where: str, code: int | None = None) -> GatewayError:
    log.warning("vectorize error: %s status=%s code=%s", where, status, code)
    if status == 429:
        return GatewayError(503, "UPSTREAM_BUSY", "The vector store is busy. Retry in a few seconds.",
                            {"Retry-After": "5"})
    if status in (400, 413, 422):
        return GatewayError(400, "INVALID_REQUEST", "The vector store couldn't take this request. Check the ids, "
                                                    "vector sizes and metadata.")
    return GatewayError(502, "UPSTREAM_ERROR", "The vector store didn't answer. Retry in a few seconds.")


MISSING = object()  # what _call returns for a 404 when missing_ok


class Vectorize:
    def __init__(self, account_id: str, token: str, prefix: str, timeout: float = 30.0,
                 client: httpx.AsyncClient | None = None):
        self.base = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/vectorize/v2/indexes"
        self.token, self.prefix = token, prefix
        self.client = client or httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=5.0))

    @property
    def configured(self) -> bool:
        return bool(self.token) and "/accounts//" not in self.base

    def index_name(self, ai_id: str) -> str:
        return f"{self.prefix}{ai_id}"

    def card_of(self, index_name: str) -> str | None:
        """The card id an index belongs to, or None when it isn't one of this environment's."""
        return index_name[len(self.prefix):] if index_name.startswith(self.prefix) else None

    async def _call(self, method: str, path: str, where: str, *, json_body=None, content: bytes | None = None,
                    content_type: str = "application/json", missing_ok: bool = False):
        headers = {"Authorization": f"Bearer {self.token}", "Content-Type": content_type}
        try:
            r = await self.client.request(method, self.base + path, json=json_body, content=content, headers=headers)
        except httpx.HTTPError as e:
            log.warning("vectorize unreachable: %s %s", where, type(e).__name__)
            raise GatewayError(502, "UPSTREAM_ERROR", "The vector store didn't answer. Retry in a few seconds.")
        if r.status_code in (404, 410) and missing_ok:  # 410: an index that was just deleted
            return MISSING
        if r.status_code >= 400:
            try:
                code = (r.json().get("errors") or [{}])[0].get("code")
            except ValueError:
                code = None
            raise _vector_error(r.status_code, where, code)
        try:
            return r.json().get("result")
        except ValueError:
            return None

    # ─── indexes ─────────────────────────────────────────────────────

    async def info(self, ai_id: str) -> dict | None:
        """{"dimensions", "vectorCount", ...} of a card's index, or None when it has none yet."""
        result = await self._call("GET", f"/{self.index_name(ai_id)}/info", "info", missing_ok=True)
        return None if result is MISSING else result

    async def create(self, ai_id: str, dimensions: int):
        await self._call("POST", "", "create", json_body={
            "name": self.index_name(ai_id), "description": "DeployKar AI card",
            "config": {"dimensions": dimensions, "metric": "cosine"}})

    async def drop(self, ai_id: str) -> bool:
        return await self._call("DELETE", f"/{self.index_name(ai_id)}", "delete index", missing_ok=True) is not MISSING

    async def drop_index(self, name: str):
        await self._call("DELETE", f"/{name}", "delete index", missing_ok=True)

    async def list_names(self) -> list[str]:
        """This environment's index names (prefix match)."""
        result = await self._call("GET", "", "list") or []
        return [i["name"] for i in result if i.get("name", "").startswith(self.prefix)]

    # ─── vectors ─────────────────────────────────────────────────────

    async def upsert(self, ai_id: str, rows: list[dict]) -> str | None:
        """rows: {"id", "values", "metadata"?, "namespace"?}. Returns Cloudflare's mutation id (kept internal)."""
        body = "\n".join(json.dumps(r, separators=(",", ":")) for r in rows).encode()
        result = await self._call("POST", f"/{self.index_name(ai_id)}/upsert", "upsert", content=body,
                                  content_type="application/x-ndjson")
        return (result or {}).get("mutationId")

    async def query(self, ai_id: str, vector: list[float], top_k: int, namespace: str | None) -> list[dict]:
        body = {"vector": vector, "topK": top_k, "returnValues": False, "returnMetadata": "all"}
        if namespace:
            body["namespace"] = namespace
        result = await self._call("POST", f"/{self.index_name(ai_id)}/query", "query", json_body=body,
                                  missing_ok=True)
        return [] if result is MISSING else (result or {}).get("matches") or []

    async def delete_ids(self, ai_id: str, ids: list[str]):
        await self._call("POST", f"/{self.index_name(ai_id)}/delete_by_ids", "delete ids", json_body={"ids": ids},
                         missing_ok=True)

    async def aclose(self):
        await self.client.aclose()
