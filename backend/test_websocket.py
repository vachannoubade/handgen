import asyncio
import websockets

async def test_connection():
    uri = "ws://127.0.0.1:8000/ws"

    async with websockets.connect(uri) as websocket:
        message = await websocket.recv()
        print("Received event:")
        print(message)

asyncio.run(test_connection())