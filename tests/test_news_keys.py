"""PC-side NewsAPI key loading: env var first, then project .env file."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stockvision.news.keys import load_newsapi_key


def test_env_var_wins(monkeypatch):
    monkeypatch.setenv("NEWSAPI_KEY", "from-env")
    assert load_newsapi_key() == "from-env"


def test_dotenv_file(monkeypatch, tmp_path):
    monkeypatch.delenv("NEWSAPI_KEY", raising=False)
    (tmp_path / ".env").write_text(
        "# a comment\nOTHER=1\nNEWSAPI_KEY = 'from-file' \n")
    assert load_newsapi_key(root=tmp_path) == "from-file"


def test_missing_everywhere(monkeypatch, tmp_path):
    monkeypatch.delenv("NEWSAPI_KEY", raising=False)
    assert load_newsapi_key(root=tmp_path) is None
