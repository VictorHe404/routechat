# ADR-0003: Plain Python orchestration, no LangGraph

- Status: accepted
- Date: 2026-12-07

## Context
The lead agent runs plan -> delegate -> verify -> retry once. Role agents make one routed LLM call per task.
Three days remain before the deadline.

## Options
1. **Plain async Python** around Router + LLMClient + a2a-sdk: small, fully under our control, easy to test.
2. **LangGraph** inside the lead: checkpointing and interrupts (useful for HITL), but HITL is cut and its
   persistence would duplicate our Postgres project state.

## Decision
Plain Python. Durable state lives in Postgres via ProjectStateStore, which is the system of record.

## Consequences
- No built-in graph visualisation; the task board and logs show the flow instead.
- Adding HITL later would mean adding an approval step to the lead loop ourselves.
