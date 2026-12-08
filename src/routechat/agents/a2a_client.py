"""Client side of A2A: the lead (and the API) call role agents through the a2a-sdk client."""

import json
import logging
from typing import Any

import httpx
from a2a.client import ClientConfig, ClientFactory
from a2a.helpers import get_data_parts, new_data_part, new_message
from a2a.types import Role, SendMessageRequest
from google.protobuf.json_format import MessageToDict

log = logging.getLogger("routechat.a2a")


class A2ACallError(RuntimeError):
    """A role agent could not be reached or returned no data."""


class A2AClient:
    """Sends one data payload to a role agent and returns its data reply."""

    def __init__(
        self,
        agent_urls: dict[str, str],
        *,
        timeout_s: float = 180.0,
        httpx_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._urls = agent_urls
        self._http = httpx_client or httpx.AsyncClient(timeout=timeout_s)
        self._clients: dict[str, Any] = {}

    @property
    def roles(self) -> set[str]:
        """Roles with a configured URL."""
        return set(self._urls)

    async def _client(self, role: str) -> Any:
        if role not in self._clients:
            url = self._urls.get(role)
            if not url:
                raise A2ACallError(f"no A2A URL configured for role {role!r}")
            factory = ClientFactory(ClientConfig(httpx_client=self._http, streaming=False))
            self._clients[role] = await factory.create_from_url(url)
        return self._clients[role]

    async def send(self, role: str, payload: dict) -> dict:
        """Send `payload` as a data part; return the first data part of the agent's reply."""
        try:
            client = await self._client(role)
            msg = new_message([new_data_part(payload)], role=Role.ROLE_USER)
            log.info(
                json.dumps(
                    {
                        "a2a": "outbound",
                        "to": role,
                        "message_id": msg.message_id,
                        "mode": payload.get("mode"),
                        "task_id": (payload.get("task") or {}).get("id"),
                    }
                )
            )
            async for event in client.send_message(SendMessageRequest(message=msg)):
                if event.HasField("message"):
                    parts = get_data_parts(event.message.parts)
                    if parts:
                        data = parts[0]
                        log.info(
                            json.dumps(
                                {
                                    "a2a": "inbound",
                                    "from": role,
                                    "message_id": event.message.message_id,
                                    "model": data.get("model"),
                                    "routed_reason": data.get("routed_reason"),
                                }
                            )
                        )
                        return data
                elif event.HasField("task"):
                    raise A2ACallError(
                        f"{role} returned a task instead of a message: "
                        f"{MessageToDict(event.task)['status']}"
                    )
        except A2ACallError:
            raise
        except Exception as exc:  # noqa: BLE001 - any transport/protocol failure
            self._clients.pop(role, None)
            raise A2ACallError(f"A2A call to {role} failed: {exc}") from exc
        raise A2ACallError(f"{role} returned no data part")
