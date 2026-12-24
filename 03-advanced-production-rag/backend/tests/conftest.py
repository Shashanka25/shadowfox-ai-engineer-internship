from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.services.rag_service import RAGService

DATA = Path(__file__).parent / "data"
PDF = DATA / "photosynthesis_notes.pdf"
TXT = DATA / "ml_basics.txt"


def make_settings(tmp_path, **overrides) -> Settings:
    base = dict(data_dir=tmp_path / "data", embedding_backend="hashing", llm_provider="mock",
                llm_retry_backoff=0, _env_file=None)
    return Settings(**{**base, **overrides})


@pytest.fixture
def settings(tmp_path):
    return make_settings(tmp_path)


@pytest.fixture
def service(settings):
    return RAGService.from_settings(settings)


@pytest.fixture
def loaded(service):
    """A service that already has both sample documents indexed."""
    service.add_documents([(PDF.name, PDF.read_bytes()), (TXT.name, TXT.read_bytes())])
    return service


@pytest.fixture
def client(service, settings):
    with TestClient(create_app(settings, service)) as c:
        yield c


class FakeLLM:
    """Scriptable LLM: `script(task, system, user) -> str`. Records every call."""
    label = "fake"

    def __init__(self, script):
        self.script, self.calls = script, []

    def generate(self, system, user):
        import re
        task = re.search(r"^TASK:\s*(\w+)", user, flags=re.M).group(1)
        self.calls.append((task, system, user))
        return self.script(task, system, user, len([c for c in self.calls if c[0] == task]))

    def stream(self, system, user):
        words = self.generate(system, user).split(" ")
        for i, w in enumerate(words):
            yield w if i == 0 else " " + w
