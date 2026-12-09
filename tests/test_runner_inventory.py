import asyncio
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

from hivemake_client import HiveMakeClient, AsyncHiveMakeClient


def test_inventory_typed_single_request_and_additive_fields():
    rid = uuid4()
    payload = {'runners': [
        {'id': str(rid), 'display_name': 'foo', 'last_seen_at': 123, 'online': False,
         'running_build': {'source_sha': 'a' * 40, 'future': True}, 'future': 'ignored'},
        {'id': str(uuid4()), 'display_name': 'foo', 'last_seen_at': 124, 'online': True},
    ]}
    sync = HiveMakeClient(api_key='test')
    sync._request = Mock(return_value=payload)
    result = sync.runner_inventory()
    sync._request.assert_called_once_with('GET', '/api/agents/runner-inventory', expect=200)
    assert result.runners[0].id == rid
    assert result.runners[0].running_build.source_sha == 'a' * 40
    assert result.runners[1].running_build is None

    async def run():
        async with AsyncHiveMakeClient(api_key='test') as client:
            client._request = AsyncMock(return_value=payload)
            assert await client.runner_inventory() == result
            client._request.assert_awaited_once_with('GET', '/api/agents/runner-inventory', expect=200)
    asyncio.run(run())
    sync._session.close()
