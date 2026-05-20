import pytest
from httpx import AsyncClient, ASGITransport

from app.main import create_app


@pytest.mark.anyio
async def test_health():
    #check health
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "OK"}
