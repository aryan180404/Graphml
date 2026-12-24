import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_project_page_is_up_to_date():
    """Fails if the results or the template changed without running scripts/build_site.py."""
    module = load_script("build_site")
    page = module.build()
    assert "{{" not in page
    assert (module.PUBLIC / "index.html").read_text() == page


def test_notebook_is_up_to_date():
    """Fails if code changed without running scripts/build_notebook.py."""
    module = load_script("build_notebook")
    assert module.OUTPUT.read_text() == module.build()
