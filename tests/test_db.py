from sqlalchemy import select

from routechat.config import Settings
from routechat.db.engine import init_db, make_engine, make_session_factory, normalize_url
from routechat.db.models import Artifact, ChatMessage, Project, Task


def _settings() -> Settings:
    return Settings(database_url="sqlite+pysqlite:///:memory:", _env_file=None)  # type: ignore[arg-type,call-arg]


def test_normalize_url_uses_psycopg() -> None:
    assert normalize_url("postgresql://u:p@h/db") == "postgresql+psycopg://u:p@h/db"
    assert normalize_url("sqlite:///x.db") == "sqlite:///x.db"


def test_create_and_read_all_core_rows() -> None:
    engine = make_engine(_settings())
    init_db(engine)
    sf = make_session_factory(engine)

    with sf.begin() as s:
        p = Project(name="todo", goal="Build a todo app")
        s.add(p)
        s.flush()
        art = Artifact(
            project_id=p.id, role="backend", kind="code", title="api", content="def f(): ..."
        )
        s.add(art)
        s.flush()
        s.add(Task(project_id=p.id, role="backend", title="API", result_artifact_id=art.id))
        s.add(ChatMessage(project_id=p.id, agent="lead", role="user", content="hi"))

    with sf() as s:
        task = s.scalars(select(Task)).one()
        assert task.status == "todo"
        assert task.depends_on == []
        assert task.retries == 0
        assert s.scalars(select(ChatMessage)).one().content == "hi"


def test_init_db_is_idempotent() -> None:
    engine = make_engine(_settings())
    init_db(engine)
    init_db(engine)
