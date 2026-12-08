"""Fake LLM provider that answers like each agent would."""

import json

from routechat.llm.types import ChatRequest, ChatResponse

CODE = (
    "from fastapi import FastAPI\n\napp = FastAPI()\n\n"
    "@app.get('/todos')\ndef list_todos():\n    return []\n"
)
HTML = (
    "<html><body><div id='app'><ul id='todos'></ul></div>"
    "<script>fetch('/todos')</script></body></html>"
)
SLIDES = "\n".join(f"## Slide {i}\n- point a\n- point b" for i in range(1, 6))
PLAN = {
    "tasks": [
        {
            "role": "backend",
            "title": "Todo API",
            "description": "FastAPI CRUD for todos",
            "depends_on": [],
        },
        {
            "role": "frontend",
            "title": "Todo page",
            "description": "HTML page using the API",
            "depends_on": [0],
        },
        {
            "role": "slides",
            "title": "Pitch",
            "description": "A 5-slide pitch deck",
            "depends_on": [],
        },
    ]
}


class FakeProvider:
    def __init__(self, name: str = "ollama", bad_first: set[str] | None = None) -> None:
        self.name = name
        self.bad_first = set(bad_first or ())
        self.calls: list[ChatRequest] = []
        self.chat_updates: list[dict] = []  # task_updates a role agent asks for in chat

    async def chat(self, req: ChatRequest) -> ChatResponse:
        self.calls.append(req)
        system = req.messages[0].content
        if "Split the user's project request" in system:
            text = json.dumps(PLAN)
        elif "Right now you are chatting with the user" in system:
            text = "Backend finished the Todo API."
            if self.chat_updates:
                text += "\nTASK_UPDATES: " + json.dumps(self.chat_updates)
        elif "Answer the user's" in system:
            text = "Backend finished the Todo API."
        elif "Backend engineer" in system:
            text = "```python\n" + CODE + "```"
            if "backend" in self.bad_first:
                self.bad_first.discard("backend")
                text = "sorry"
        elif "Frontend engineer" in system:
            text = HTML
        else:
            text = SLIDES
        return ChatResponse(
            text=text,
            provider=self.name,
            model=req.model,  # type: ignore[arg-type]
            tokens_in=10,
            tokens_out=20,
        )

    async def stream(self, req: ChatRequest):
        yield (await self.chat(req)).text
