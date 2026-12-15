import sys
from pathlib import Path

from src.convert import convert_infer


def test_conversion_reads_project_config(monkeypatch, capsys):
    root = Path(__file__).resolve().parents[1]
    assert convert_infer.NEW_TOK_FILE.is_file()
    monkeypatch.setattr(sys, "argv", ["convert_infer", "--text", "Une meuf"])

    def load_adapter(path):
        assert Path(path).resolve() == convert_infer.ADAPTER_DIR.resolve()
        return None, None

    monkeypatch.chdir(root)
    monkeypatch.setattr(convert_infer, "build_model", load_adapter)
    monkeypatch.setattr(convert_infer, "generate_once", lambda model, tok, text, **kwargs: text)
    convert_infer.main()
    assert capsys.readouterr().out.strip() == "Une meuf"
