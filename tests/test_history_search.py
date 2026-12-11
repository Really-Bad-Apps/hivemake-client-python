import asyncio
from unittest.mock import AsyncMock, patch

import pytest
from hivemake_client import AsyncHiveMakeClient, HiveMakeClient


def test_sync_explicit_path_and_unavailable():
    client = HiveMakeClient(api_key='fixture', base_url='https://fixture.invalid')
    try:
        with patch.object(client, '_request', return_value={'status':'unavailable','reason':'history_not_ready'}) as request:
            assert client.search_history('old decision', 3).reason == 'history_not_ready'
            request.assert_called_once_with('POST', '/api/knowledge/history-search',
                                           json_body={'query':'old decision','limit':3}, expect=200)
        with patch.object(client, '_request') as request:
            with pytest.raises(ValueError):
                client.search_history('x', 11)
            request.assert_not_called()

    finally:
        client._session.close()

def test_async_explicit_path_and_empty():
    async def run():
        async with AsyncHiveMakeClient(api_key='fixture', base_url='https://fixture.invalid') as client:
            with patch.object(client, '_request', new_callable=AsyncMock) as request:
                request.return_value = {'status':'ready','matches':[],'coverage':'qualified_snapshot','indexed_at':10}
                result = await client.search_history('old decision')
                assert result.status == 'ready' and not result.matches
                request.assert_awaited_once_with('POST', '/api/knowledge/history-search',
                                                json_body={'query':'old decision','limit':5}, expect=200)
    asyncio.run(run())
