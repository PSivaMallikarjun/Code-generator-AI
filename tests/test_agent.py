import json
import tempfile
import unittest
from pathlib import Path

from codegen_agent.agent import (
    FileChange,
    apply_changes,
    collect_context,
    parse_changes,
    validate_ollama_url,
)


class AgentTests(unittest.TestCase):
    def test_validate_ollama_url_allows_loopback_only(self):
        self.assertEqual(validate_ollama_url("http://127.0.0.1:11434/"), "http://127.0.0.1:11434")
        self.assertEqual(validate_ollama_url("http://localhost:11434"), "http://localhost:11434")
        for url in ("https://localhost:11434", "http://example.com:11434", "http://127.0.0.1:11434/api"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                validate_ollama_url(url)

    def test_context_skips_secrets_and_ignored_directories(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "app.py").write_text("print('hello')", encoding="utf-8")
            (root / ".env").write_text("TOKEN=do-not-send", encoding="utf-8")
            (root / ".git").mkdir()
            (root / ".git" / "config").write_text("private", encoding="utf-8")
            context = collect_context(root)
            self.assertEqual([path for path, _ in context], ["app.py"])

    def test_parse_rejects_paths_outside_workspace(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            payload = {"files": [{"path": "../outside.py", "content": "bad"}]}
            with self.assertRaisesRegex(ValueError, "Unsafe generated file path"):
                parse_changes(json.dumps(payload), root)

    def test_apply_changes_writes_nested_generated_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            changes = [FileChange("src/generated.py", "answer = 42\n")]
            written = apply_changes(root, changes)
            self.assertEqual(len(written), 1)
            self.assertEqual((root / "src" / "generated.py").read_text(encoding="utf-8"), "answer = 42\n")


if __name__ == "__main__":
    unittest.main()
