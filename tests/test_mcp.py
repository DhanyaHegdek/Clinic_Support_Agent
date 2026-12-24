
import asyncio

from mcp.shared.memory import create_connected_server_and_client_session

from app.mcp_server import mcp


def test_the_mcp_server_offers_only_read_only_tools():
    async def names():
        async with create_connected_server_and_client_session(mcp) as client:
            return {tool.name for tool in (await client.list_tools()).tools}

    assert asyncio.run(names()) == {
        "find_doctors",
        "get_doctor_profile",
        "check_slots",
        "search_handbook",
    }
