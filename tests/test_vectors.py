"""/v1/vectors: an AI card's vector store on Cloudflare Vectorize (a fake one here), inside the free plan."""
import hashlib
import math

import fakeredis
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.errors import GatewayError
from app.main import create_app
from app.store import AIRecord
from tests.fakes import FakeProvider, FakeStore

KEY = "dkai_live_" + "v" * 40
AUTH = {"Authorization": f"Bearer {KEY}"}
CARD_ID = "44444444-4444-4444-4444-444444444444"


class FakeVectorize:
    configured = True

    def __init__(self, prefix="dk-"):
        self.prefix = prefix
        self.indexes: dict[str, dict] = {}  # name -> {"dims", "rows": {id: row}}
        self.calls: list[str] = []

    def index_name(self, ai_id):
        return f"{self.prefix}{ai_id}"

    def card_of(self, name):
        return name[len(self.prefix):] if name.startswith(self.prefix) else None

    async def info(self, ai_id):
        idx = self.indexes.get(self.index_name(ai_id))
        return {"dimensions": idx["dims"], "vectorCount": len(idx["rows"])} if idx else None

    async def create(self, ai_id, dimensions):
        self.calls.append("create")
        self.indexes[self.index_name(ai_id)] = {"dims": dimensions, "rows": {}}

    async def drop(self, ai_id):
        return self.indexes.pop(self.index_name(ai_id), None) is not None

    async def drop_index(self, name):
        self.indexes.pop(name, None)

    async def list_names(self):
        return [n for n in self.indexes if n.startswith(self.prefix)]

    async def upsert(self, ai_id, rows):
        idx = self.indexes[self.index_name(ai_id)]
        for r in rows:
            if len(r["values"]) != idx["dims"]:
                raise GatewayError(400, "INVALID_REQUEST", "size")
            idx["rows"][r["id"]] = r

    async def query(self, ai_id, vector, top_k, namespace):
        idx = self.indexes.get(self.index_name(ai_id))
        if not idx:
            return []

        def cos(a, b):
            dot = sum(x * y for x, y in zip(a, b))
            return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)) or 1)
        # like Cloudflare: no namespace = every namespace
        rows = [r for r in idx["rows"].values() if namespace is None or r.get("namespace") == namespace]
        scored = sorted(({"id": r["id"], "score": cos(vector, r["values"]), "metadata": r["metadata"]} for r in rows),
                        key=lambda m: -m["score"])
        return scored[:top_k]

    async def delete_ids(self, ai_id, ids):
        idx = self.indexes.get(self.index_name(ai_id))
        for i in ids:
            (idx or {"rows": {}})["rows"].pop(i, None)


class WordProvider(FakeProvider):
    """Embeddings from the words in each text (so similar texts are close), 64 numbers each."""

    async def embeddings(self, body):
        self.sent.append(("embeddings", body))
        out = []
        for i, text in enumerate(body["input"]):
            v = [0.0] * 64
            for w in text.lower().split():
                v[int(hashlib.md5(w.strip(".,?").encode()).hexdigest(), 16) % 64] += 1
            out.append({"index": i, "embedding": v})
        return {"data": out, "usage": {"prompt_tokens": 5 * len(body["input"])}}


@pytest.fixture
def world():
    store, provider, vz = FakeStore(), WordProvider(), FakeVectorize()
    store.cards[hashlib.sha256(KEY.encode()).hexdigest()] = AIRecord(
        ai_id=CARD_ID, user_id="22222222-2222-2222-2222-222222222222", team_id=None,
        default_chat_model=None, default_embedding_model=None, monthly_budget_paise=10_000)

    async def active():
        return set(store.active)
    store.active = {CARD_ID}
    store.active_card_ids = active
    redis = fakeredis.FakeAsyncRedis(decode_responses=True)
    settings = Settings(DATABASE_URL="postgresql://unused", USAGE_FLUSH_SECONDS=3600, CF_DAILY_NEURONS=10**9,
                        CF_CARD_DAILY_NEURONS=10**9, VECTORS_PER_CARD=5, VECTOR_STORED_DIMS=64 * 8,
                        VECTOR_QUERIES_PER_DAY=3, VECTOR_STORES=2)
    app = create_app(settings, store=store, redis=redis, providers={"cloudflare": provider}, vectorize=vz)
    with TestClient(app, base_url="https://ai.deploykar.tech") as client:
        client.vz, client.provider, client.store, client.app_ = vz, provider, store, app
        yield client


def upsert(client, items, **extra):
    return client.post("/v1/vectors/upsert", headers=AUTH, json={"items": items, **extra})


def query(client, **body):
    return client.post("/v1/vectors/query", headers=AUTH, json=body)


DOCS = [{"id": "refunds", "text": "Refunds are given within 7 days of joining.", "metadata": {"file": "fees.pdf"}},
        {"id": "timings", "text": "Classes run Monday to Saturday in the morning.", "metadata": {"file": "rules.pdf"}},
        {"id": "tests", "text": "Weekly tests are held every Saturday at 10 am.", "metadata": {"file": "rules.pdf"}}]


def test_store_text_then_search_it(world):
    r = upsert(world, DOCS)
    assert r.status_code == 200 and r.json()["upserted"] == 3 and r.json()["dimensions"] == 64
    assert world.vz.calls == ["create"]  # the store is made on the first upsert
    assert world.provider.sent[-1][1]["model"] == "@cf/baai/bge-base-en-v1.5"  # the card's embedding model
    r = query(world, text="When are the weekly tests held?", top_k=2)
    top = r.json()["matches"][0]
    assert top["id"] == "tests" and top["metadata"]["text"].startswith("Weekly tests")
    assert top["metadata"]["file"] == "rules.pdf"
    assert world.get("/v1/vectors", headers=AUTH).json() == {"vectors": 3, "dimensions": 64, "limit": 5}


def test_namespaces(world):
    upsert(world, DOCS)
    upsert(world, [{"id": "other", "text": "Weekly tests are held every Saturday at 10 am.", "metadata": {}}],
           namespace="branch-2")
    ids = [m["id"] for m in query(world, text="weekly tests", namespace="branch-2").json()["matches"]]
    assert ids == ["other"]
    ids = [m["id"] for m in query(world, text="weekly tests", top_k=5).json()["matches"]]
    assert "other" in ids and "tests" in ids  # no namespace: all of the card's entries


def test_own_vectors_and_size_checks(world):
    assert upsert(world, [{"id": "a", "values": [0.1] * 40}]).status_code == 200
    r = upsert(world, [{"id": "b", "values": [0.1] * 41}])
    assert r.status_code == 400 and "DELETE /v1/vectors" in r.text
    assert query(world, vector=[0.1] * 40).json()["matches"][0]["id"] == "a"


def test_limits_while_free(world):
    assert upsert(world, DOCS).status_code == 200
    r = upsert(world, [{"id": f"x{i}", "text": f"word{i}"} for i in range(3)])  # 3 + 3 > 5 per card
    assert r.status_code == 429 and r.json()["error"]["code"] == "VECTOR_LIMIT"
    for _ in range(3):
        assert query(world, text="tests").status_code == 200
    r = query(world, text="tests")  # 3 searches a day here
    assert r.status_code == 429 and "free vector searches" in r.text


def test_stored_space_for_the_environment(world):
    upsert(world, DOCS)  # 3 x 64 of 512
    world.portal.call(world.app_.state.quota.set_vector_stored, 64 * 7)
    r = upsert(world, [{"id": "more", "text": "one more"}, {"id": "more2", "text": "and another"}])
    assert r.status_code == 429 and "free vector space" in r.text


def test_delete_and_drop(world):
    upsert(world, DOCS)
    assert world.post("/v1/vectors/delete", headers=AUTH, json={"ids": ["refunds"]}).json()["deleted"] == 1
    assert world.get("/v1/vectors", headers=AUTH).json()["vectors"] == 2
    assert world.delete("/v1/vectors", headers=AUTH).json() == {"deleted": True}
    assert world.get("/v1/vectors", headers=AUTH).json()["vectors"] == 0
    assert query(world, text="tests").json()["matches"] == []


def test_deleted_cards_lose_their_store(world):
    upsert(world, DOCS)
    world.vz.indexes["dk-55555555-5555-5555-5555-555555555555"] = {"dims": 64, "rows": {"z": {}}}  # card deleted
    world.vz.indexes["dev-66666666"] = {"dims": 64, "rows": {}}  # dev's: never touched from prod
    world.portal.call(world.app_.state.reconcile_vectors)
    assert set(world.vz.indexes) == {f"dk-{CARD_ID}", "dev-66666666"}
    assert world.portal.call(world.app_.state.quota.vector_stored) == 3 * 64


@pytest.mark.parametrize("bad", [
    {"items": []}, {"items": [{"id": "a"}]}, {"items": [{"id": "", "text": "x"}]},
    {"items": [{"id": "a" * 65, "text": "x"}]}, {"items": [{"id": "a", "text": "x"}, {"id": "a", "text": "y"}]},
    {"items": [{"id": "a", "text": "x" * 8001}]}, {"items": [{"id": "a", "values": ["x"] * 40}]},
    {"items": [{"id": "a", "text": "x", "metadata": {"blob": "y" * 9000}}]},
    {"items": [{"id": "a", "text": "x"}], "namespace": 5},
])
def test_bad_upserts(world, bad):
    assert world.post("/v1/vectors/upsert", headers=AUTH, json=bad).status_code == 400


def test_bad_queries(world):
    assert query(world).status_code == 400
    assert query(world, text="a", vector=[1.0] * 40).status_code == 400
    assert query(world, text="a", top_k=21).status_code == 400
    r = query(world, text="a", filter={"file": "x"})
    assert r.status_code == 400 and "namespace" in r.text


def test_needs_a_key_and_a_store(world):
    assert world.post("/v1/vectors/query", json={"text": "a"}).status_code == 401
    world.vz.configured = False
    r = query(world, text="a")
    assert r.status_code == 503 and r.json()["error"]["code"] == "VECTORS_UNAVAILABLE"
