import typer
from typer.testing import CliRunner
from secure_rag.cli import chat, _is_upstream_error


# Create a temporary Typer app for testing
app = typer.Typer()
app.command()(chat)


def test_is_upstream_error():
    class MockOpenAIError(Exception):
        pass
    MockOpenAIError.__module__ = "openai.error"
    assert _is_upstream_error(MockOpenAIError()) is True

    class NormalError(Exception):
        pass
    NormalError.__module__ = "builtins"
    assert _is_upstream_error(NormalError()) is False


def test_cli_help():
    runner = CliRunner()
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    # Avoid asserting on wrapped panel text; the usage line is stable.
    assert "Usage:" in result.output


def test_cli_help_lists_phase3_flags():
    # Inspect the registered Click options rather than the rendered help text:
    # Rich truncates long option names ("--mask-mo…") when the console is
    # narrow, so asserting on `--help` output is width- and version-dependent.
    command = typer.main.get_command(app)
    registered = {
        option for param in command.params for option in getattr(param, "opts", [])
    }
    for flag in (
        "--mask-mode",
        "--transform",
        "--detector-profile",
        "--policy",
        "--k",
        "--log-level",
    ):
        assert flag in registered


def test_cli_threads_phase3_flags(tmp_path, monkeypatch):

    captured = {}

    def fake_build_rag(file_path, **kwargs):
        captured["build"] = kwargs
        return object(), ["chunk1"]

    def fake_rag_answer(query, vs, chunks, **kwargs):
        captured["answer"] = kwargs
        yield "answer"

    monkeypatch.setattr("secure_rag.cli.build_rag", fake_build_rag)
    monkeypatch.setattr("secure_rag.cli.rag_answer", fake_rag_answer)

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            str(tmp_path / "dummy.txt"),
            "--mask-mode",
            "post_retrieval",
            "--transform",
            "pseudonymisation",
            "--detector-profile",
            "hybrid",
            "--k",
            "3",
        ],
        input="what\nexit\n",
    )

    assert result.exit_code == 0, result.output
    assert captured["build"]["mask_mode"] == "post_retrieval"
    assert captured["build"]["transform"] == "pseudonymisation"
    assert captured["build"]["detector_profile"] == "hybrid"
    assert captured["answer"]["mask_mode"] == "post_retrieval"
    assert captured["answer"]["transform"] == "pseudonymisation"
    assert captured["answer"]["detector_profile"] == "hybrid"
    assert captured["answer"]["k"] == 3


def test_cli_chat_exit(tmp_path, monkeypatch):
    # Mock build_rag and rag_answer to avoid heavy loading and API dependencies
    monkeypatch.setattr(
        "secure_rag.cli.build_rag", lambda path, **kwargs: (object(), ["chunk1"])
    )

    runner = CliRunner()
    # Provide 'exit' to exit immediately
    result = runner.invoke(app, [str(tmp_path / "dummy.txt")], input="exit\n")
    assert result.exit_code == 0
    assert "Secure RAG" in result.output
    assert "Initializing" in result.output
    assert "Ready" in result.output
    assert "Exiting" in result.output


def test_cli_chat_query(tmp_path, monkeypatch):
    # Mock build_rag and rag_answer
    monkeypatch.setattr(
        "secure_rag.cli.build_rag", lambda path, **kwargs: (object(), ["chunk1"])
    )

    def mock_rag_answer(query, vs, chunks, **kwargs):
        yield "This is a mock answer."

    monkeypatch.setattr("secure_rag.cli.rag_answer", mock_rag_answer)

    runner = CliRunner()
    # Query: 'what' followed by 'exit'
    result = runner.invoke(app, [str(tmp_path / "dummy.txt")], input="what\nexit\n")
    assert result.exit_code == 0
    assert "Secure RAG" in result.output
    assert "This is a mock answer." in result.output
    assert "Sources" in result.output
