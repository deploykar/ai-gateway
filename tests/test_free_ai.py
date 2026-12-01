"""Cloudflare's free daily allowance (shared with deploypilot) and Bedrock switched off: no request may cost money."""
import hashlib

import fakeredis
import pytest
from fastapi.testclient import TestClient
from redis.exceptions import RedisError

from app import catalog
from app.config import Settings
from app.main import create_app
from app.store import AIRecord
from tests.fakes import FakeProvider, FakeStore

KEY_A, KEY_B = "dkai_live_" + "a" * 40, "dkai_live_" + "b" * 40


def _card(ai_id):
    return AIRecord(ai_id=ai_id, user_id="22222222-2222-2222-2222-222222222222", team_id=None,
                    default_chat_model=None, default_embedding_model=None, monthly_budget_paise=10_000)


@pytest.fixture
def world():
    store, provider = FakeStore(), FakeProvider()
    store.cards[hashlib.sha256(KEY_A.encode()).hexdigest()] = _card("11111111-1111-1111-1111-111111111111")
    store.cards[hashlib.sha256(KEY_B.encode()).hexdigest()] = _card("33333333-3333-3333-3333-333333333333")
    redis = fakeredis.FakeAsyncRedis(decode_responses=True)
    # one answer = 3000 in + 400 out on gpt-oss-20b = 39 neurons (FakeProvider's usage)
    settings = Settings(DATABASE_URL="postgresql://unused", USAGE_FLUSH_SECONDS=3600,
                        CF_DAILY_NEURONS=100, CF_CARD_DAILY_NEURONS=60)
    app = create_app(settings, store=store, redis=redis, providers={"cloudflare": provider})
    with TestClient(app, base_url="https://ai.deploykar.tech") as client:
        client.provider, client.redis, client.app_ = provider, redis, app
        yield client


def ask(client, key):
    return client.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"},
                       json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]})


def test_neurons_follow_cloudflares_meter():
    assert catalog.neurons(catalog.MODELS["gpt-oss-20b"], 3000, 400) == 39
    assert catalog.neurons(catalog.MODELS["bge-base-en-v1.5"], 1000) == 7
    assert catalog.neurons(catalog.MODELS["nova-lite"], 1000, 1000) == 0  # not Cloudflare


def test_a_card_stops_at_its_daily_share(world):
    assert [ask(world, KEY_A).status_code for _ in range(3)] == [200, 200, 429]  # 39, 78 ≥ 60
    r = ask(world, KEY_A)
    assert r.json()["error"]["code"] == "DAILY_LIMIT" and "This AI card" in r.text
    assert int(r.headers["Retry-After"]) > 0
    assert ask(world, KEY_B).status_code == 200  # another card still has its share


def test_the_gateway_stops_at_its_daily_share(world):
    ask(world, KEY_A), ask(world, KEY_A)  # 78
    ask(world, KEY_B)                     # 117 ≥ 100
    r = ask(world, KEY_B)
    assert r.status_code == 429 and "Today's free AI is used up" in r.text
    calls = len(world.provider.sent)
    ask(world, KEY_B)
    assert len(world.provider.sent) == calls  # Cloudflare is never called over the cap


def test_embeddings_count_too(world):
    r = world.post("/v1/embeddings", headers={"Authorization": f"Bearer {KEY_A}"},
                   json={"model": "embed", "input": ["x" * 40] * 4})
    assert r.status_code == 200
    used = world.portal.call(world.redis.get, f"aigw:cfc:11111111-1111-1111-1111-111111111111:"
                                              f"{world.app_.state.quota._today()[0]}")
    assert int(used) == catalog.neurons(catalog.MODELS["bge-base-en-v1.5"], 40)


def test_no_redis_no_cloudflare(world, monkeypatch):
    async def broken(*a, **k):
        raise RedisError("down")
    monkeypatch.setattr(world.app_.state.quota.redis, "mget", broken)
    r = ask(world, KEY_A)
    assert r.status_code == 503 and r.json()["error"]["code"] == "UPSTREAM_BUSY"
    assert world.provider.sent == []


def test_bedrock_is_off_by_default(world):
    assert Settings(DATABASE_URL="x").BEDROCK_ENABLED is False
    r = world.post("/v1/chat/completions", headers={"Authorization": f"Bearer {KEY_A}"},
                   json={"model": "nova-lite", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 503 and r.json()["error"]["code"] == "MODEL_UNAVAILABLE"
    ids = {m["id"] for m in world.get("/v1/models", headers={"Authorization": f"Bearer {KEY_A}"}).json()["data"]}
    assert "gpt-oss-20b" in ids and "fast" in ids
    assert not ids & {"nova-lite", "claude-haiku-5-5", "titan-embed-v2", "claude"}
