"""Thin async HTTP client; evaluation code imports no application internals."""

import json
from typing import Any

import httpx


class ApiError(Exception):
    """A transport, HTTP, or response-shape failure with a safe public message."""

    def __init__(self, status: int, body: str) -> None:
        """Retain response detail without including it in persisted exception strings."""
        super().__init__(f"RouteChat API request failed (status {status})")
        self.status = status
        self.body = body


class ApiClient:
    """Use the public RouteChat contract with bounded request timeouts."""

    def __init__(self, base_url: str) -> None:
        """Create a reusable client with a ten-second default timeout."""
        self._http = httpx.AsyncClient(base_url=base_url.rstrip("/") + "/", timeout=10.0)

    async def close(self) -> None:
        """Release the HTTP connection pool."""
        await self._http.aclose()

    async def _request(
        self,
        method: str,
        path: str,
        shape: type,
        *,
        body: dict | None = None,
        params: dict | None = None,
        timeout: float = 10.0,
    ) -> Any:
        try:
            response = await self._http.request(
                method, path, json=body, params=params, timeout=timeout
            )
        except httpx.RequestError as exc:
            raise ApiError(0, "Cannot reach the RouteChat API") from exc
        if not response.is_success:
            raise ApiError(response.status_code, response.text)
        try:
            data = response.json()
        except ValueError as exc:
            raise ApiError(response.status_code, "Invalid JSON response") from exc
        if not isinstance(data, shape):
            raise ApiError(response.status_code, "Unexpected response shape")
        return data

    async def health(self) -> dict:
        """Fetch liveness information."""
        return await self._request("GET", "/health", dict)

    async def ready(self) -> dict:
        """Fetch readiness or raise for an unavailable dependency."""
        return await self._request("GET", "/ready", dict)

    async def list_models(self) -> list[dict]:
        """List the registered models."""
        return await self._request("GET", "/models", list)

    async def create_project(self, name: str, goal: str) -> dict:
        """Create a fresh evaluation project."""
        return await self._request("POST", "/projects", dict, body={"name": name, "goal": goal})

    async def get_project(self, project_id: int) -> dict:
        """Fetch a durable project."""
        return await self._request("GET", f"/projects/{project_id}", dict)

    async def list_tasks(self, project_id: int) -> list[dict]:
        """List task state for polling and recall."""
        return await self._request("GET", f"/projects/{project_id}/tasks", list)

    async def list_artifacts(self, project_id: int) -> list[dict]:
        """List generated project artifacts."""
        return await self._request("GET", f"/projects/{project_id}/artifacts", list)

    async def list_decisions(self, project_id: int) -> list[dict]:
        """List recorded decisions."""
        return await self._request("GET", f"/projects/{project_id}/decisions", list)

    async def list_messages(self, project_id: int, agent: str | None = None) -> list[dict]:
        """List messages, optionally filtering by agent."""
        return await self._request(
            "GET",
            f"/projects/{project_id}/messages",
            list,
            params={"agent": agent} if agent is not None else None,
        )

    # Seed writes for the memory suite. They use the dev-only /debug hooks (APP_ENV=dev).
    async def create_task(self, project_id: int, **task: Any) -> dict:
        """Create one task with a given status."""
        body = {"project_id": project_id, "tasks": [task]}
        return await self._request("POST", "/debug/tasks", dict, body=body)

    async def add_decision(self, project_id: int, **decision: Any) -> dict:
        """Record one decision."""
        return await self._request(
            "POST", "/debug/decisions", dict, body={"project_id": project_id, **decision}
        )

    async def write_artifact(self, project_id: int, **artifact: Any) -> dict:
        """Store one artifact."""
        return await self._request(
            "POST", "/debug/artifacts", dict, body={"project_id": project_id, **artifact}
        )

    async def get_usage(self, project_id: int) -> dict:
        """Read cumulative usage for before/after deltas."""
        return await self._request("GET", f"/projects/{project_id}/usage", dict)

    async def chat(self, project_id: int, agent: str, message: str, model: str = "auto") -> dict:
        """Send one chat turn, representing a 429 as a G4-blocked reply."""
        try:
            return await self._request(
                "POST",
                f"/projects/{project_id}/chat",
                dict,
                body={"agent": agent, "message": message, "model": model},
                timeout=180.0,
            )
        except ApiError as exc:
            if exc.status != 429:
                raise
            try:
                data = json.loads(exc.body)
            except ValueError:
                data = {}
            reason = data.get("block_reason") if isinstance(data, dict) else None
            if not isinstance(reason, str):
                reason = "Rate limited"
            return {
                "reply": reason,
                "blocked_by": "G4",
                "block_reason": reason,
                "provider": None,
                "model": None,
                "tier": None,
                "routed_reason": None,
            }
