"""The suite must not reach the developer's own Valkey, Elasticsearch or database."""
import os

import pytest

from src.agentrag.config import settings
from src.agentrag.observability import cost


def test_valkey_is_off_and_the_test_reset_leaves_the_stored_history(monkeypatch):
    assert settings.REDIS_URL is None

    class _Valkey:
        deleted: list[str] = []

        def delete(self, key):
            self.deleted.append(key)

    client = _Valkey()
    monkeypatch.setattr(cost, "_sync_client", lambda: client)
    cost.reset_ledger()
    assert client.deleted == []
    cost.clear_shared_ledger()  # what POST /metrics/cost/reset calls
    assert client.deleted == [cost._STREAM_KEY]


@pytest.mark.skipif(bool(os.environ.get("CI")), reason="CI uses throwaway services")
def test_the_apps_own_stores_are_not_used():
    assert settings.POSTGRES_DB.endswith("_test")
    assert settings.ELASTICSEARCH_URL == "http://127.0.0.1:1"
