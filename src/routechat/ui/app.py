"""Streamlit workspace for project conversations, tasks, artifacts, and usage."""

import streamlit as st
from pydantic import ValidationError

from routechat.ui.api_client import Agent, ApiClient, ApiError, ChatMessage, ChatReply
from routechat.ui.mock_api import MockApiClient
from routechat.ui.settings import UISettings

type Client = ApiClient | MockApiClient
_AGENTS: list[Agent] = ["lead", "backend", "frontend", "slides"]


def _show_error(error: ApiError) -> None:
    if error.status == 0:
        st.error("Could not reach the RouteChat API. Check that the server is running, then retry.")
    elif error.status == 404:
        st.error(
            "This project or resource is no longer available. Refresh and choose a project again."
        )
    else:
        st.error("The server could not complete this request. Please try again.")


def _get_client(settings: UISettings) -> Client:
    signature = (settings.mock_api, settings.api_base_url)
    if st.session_state.get("_client_signature") != signature:
        previous = st.session_state.get("_api_client")
        if previous is not None:
            previous.close()
        st.session_state["_api_client"] = (
            MockApiClient() if settings.mock_api else ApiClient(settings.api_base_url)
        )
        st.session_state["_client_signature"] = signature
    return st.session_state["_api_client"]


def _sidebar(client: Client, mock: bool) -> tuple[int | None, Agent, str]:
    with st.sidebar:
        st.header("Workspace")
        if mock:
            st.badge("Mock mode", color="violet")
        try:
            projects = client.list_projects()
        except ApiError as error:
            _show_error(error)
            projects = []
        names = {project.id: project.name for project in projects}
        pending = st.session_state.pop("_pending_project_id", None)
        if pending in names:
            st.session_state["project_id"] = pending
        if st.session_state.get("project_id") not in names:
            st.session_state["project_id"] = projects[0].id if projects else None
        project_id = st.selectbox(
            "Project",
            list(names),
            format_func=names.__getitem__,
            key="project_id",
            index=0 if projects else None,
            disabled=not projects,
            placeholder="Create a project",
        )
        with st.form("new_project", clear_on_submit=True):
            st.subheader("New project")
            name = st.text_input("Name", key="new_project_name")
            goal = st.text_area("Goal", key="new_project_goal", height=100)
            if st.form_submit_button("Create project", width="stretch"):
                if not name.strip() or not goal.strip():
                    st.error("Enter a name and a goal for your project.")
                else:
                    try:
                        project = client.create_project(name.strip(), goal.strip())
                    except ApiError as error:
                        _show_error(error)
                    else:
                        st.session_state["_pending_project_id"] = project.id
                        st.rerun()
        agent = st.radio("Agent", _AGENTS, format_func=str.title, key="agent")
        choices = {"auto": "Auto"}
        try:
            for model in client.list_models():
                identifier = f"{model.provider}/{model.model}"
                choices[identifier] = identifier + (" (local)" if model.local else "")
        except ApiError:
            st.warning("Models are unavailable. Auto will let the server choose.")
        if st.session_state.get("selected_model") not in choices:
            st.session_state["selected_model"] = "auto"
        model = st.selectbox(
            "Model", list(choices), format_func=choices.__getitem__, key="selected_model"
        )
        st.caption("PII and budget rules always take priority over a model choice.")
        if st.button("Refresh workspace", width="stretch"):
            st.rerun()
    return project_id, agent, model


def _assistant_details(message: ChatMessage | ChatReply) -> None:
    st.caption(f"{message.model or '—'} · {message.tier or '—'} · {message.routed_reason or '—'}")
    if message.blocked_by:
        reason = message.block_reason or (
            message.content if isinstance(message, ChatMessage) else message.reply
        )
        st.error(f"Blocked by {message.blocked_by}: {reason}")


def _chat(client: Client, project_id: int, agent: Agent, model: str) -> None:
    try:
        messages = client.list_messages(project_id, agent=agent)
    except ApiError as error:
        _show_error(error)
        messages = []
    if not messages:
        st.info(f"Start a conversation with {agent.title()} about this project.")
    for message in messages:
        if message.role == "a2a":
            with st.expander("A2A message", expanded=False):
                st.markdown(message.content)
        else:
            with st.chat_message(message.role):
                st.markdown(message.content)
                if message.role == "assistant":
                    _assistant_details(message)
    prompt = st.chat_input(f"Message {agent.title()}...", key=f"chat_{project_id}_{agent}")
    if prompt and prompt.strip():
        with st.chat_message("user"):
            st.markdown(prompt)
        try:
            with st.spinner(f"{agent.title()} is working..."):
                reply = client.chat(project_id, agent, prompt, model=model)
        except ApiError as error:
            _show_error(error)
        else:
            with st.chat_message("assistant"):
                st.markdown(reply.reply)
                _assistant_details(reply)


def _task_board(client: Client, project_id: int) -> None:
    try:
        initial = client.list_tasks(project_id)
    except ApiError as error:
        _show_error(error)
        return
    polling = any(task.status == "doing" for task in initial)

    @st.fragment(run_every=3 if polling else None)
    def board() -> None:
        try:
            tasks = client.list_tasks(project_id)
        except ApiError as error:
            _show_error(error)
            return
        if any(task.status == "doing" for task in tasks) != polling:
            # Reconfigure the timer and refresh artifacts/cost when activity changes.
            st.rerun()
        if polling:
            st.caption("Updates every 3 seconds while tasks are running.")
        if st.button("Refresh tasks", key="refresh_tasks"):
            st.rerun()
        for column, status, label in zip(
            st.columns(4),
            ("todo", "doing", "done", "failed"),
            ("To do", "Doing", "Done", "Failed"),
            strict=True,
        ):
            with column:
                matching = [task for task in tasks if task.status == status]
                st.subheader(f"{label} · {len(matching)}")
                for task in matching:
                    with st.container(border=True):
                        st.caption(task.role.title())
                        st.write(task.title)
                        st.caption(task.description)
                        if task.retries > 0:
                            st.caption(f"Retries: {task.retries}")
                if not matching:
                    st.caption("No tasks")

    board()


def _artifacts(client: Client, project_id: int) -> None:
    try:
        artifacts = client.list_artifacts(project_id)
    except ApiError as error:
        _show_error(error)
        return
    if not artifacts:
        st.info("Artifacts will appear here as your agents finish work.")
    for artifact in artifacts:
        with st.expander(artifact.title):
            st.caption(f"{artifact.role.title()} · {artifact.kind}")
            if artifact.kind in {"code", "ui"}:
                st.code(artifact.content, language="python" if artifact.kind == "code" else None)
            else:
                st.markdown(artifact.content)


def _cost(client: Client, project_id: int) -> None:
    try:
        usage = client.get_usage(project_id)
    except ApiError as error:
        _show_error(error)
        return
    cost_column, budget_column = st.columns(2)
    cost_column.metric("Total cost (USD)", f"${usage.cost_usd:.4f}")
    budget_column.metric("Budget remaining", f"${usage.budget_remaining_usd:.4f}")
    metrics = (
        ("Tokens in", f"{usage.tokens_in:,}"),
        ("Tokens out", f"{usage.tokens_out:,}"),
        ("Calls", str(usage.calls)),
    )
    for column, (label, value) in zip(st.columns(3), metrics, strict=True):
        column.metric(label, value)
    st.subheader("By model")
    if usage.by_model:
        st.table(
            [
                {
                    "Provider": row.provider,
                    "Model": row.model,
                    "Calls": row.calls,
                    "Tokens in": row.tokens_in,
                    "Tokens out": row.tokens_out,
                    "Cost (USD)": f"${row.cost_usd:.4f}",
                }
                for row in usage.by_model
            ]
        )
    else:
        st.info("No model usage yet.")


def main() -> None:
    """Render the standalone UI using either HTTP or a session-local mock client."""
    st.set_page_config(page_title="RouteChat", layout="wide")
    st.title("RouteChat")
    st.caption("One workspace for your agent team.")
    try:
        settings = UISettings()
    except ValidationError:
        st.error("Check the UI settings: API_BASE_URL and MOCK_API.")
        return
    client = _get_client(settings)
    project_id, agent, model = _sidebar(client, settings.mock_api)
    if project_id is None:
        st.info("Create a project in the sidebar to get started.")
        return
    try:
        project = client.get_project(project_id)
    except ApiError as error:
        _show_error(error)
        return
    st.subheader(project.name)
    st.caption(project.goal)
    chat_tab, tasks_tab, artifacts_tab, cost_tab = st.tabs(
        ["Chat", "Task board", "Artifacts", "Cost"]
    )
    with chat_tab:
        _chat(client, project_id, agent, model)
    with tasks_tab:
        _task_board(client, project_id)
    with artifacts_tab:
        _artifacts(client, project_id)
    with cost_tab:
        _cost(client, project_id)


if __name__ == "__main__":
    main()
