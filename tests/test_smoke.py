from pathlib import Path
import unittest

import synergy_opt


class TestRepoSkeleton(unittest.TestCase):
    def test_package_version(self) -> None:
        self.assertEqual(synergy_opt.__version__, "0.1.0")

    def test_tracked_layout_and_rules_exist(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        for rel_path in (
            "AGENTS.md",
            "README.md",
            ".gitignore",
            "pyproject.toml",
            "configs/protocols",
            "src/synergy_opt/__init__.py",
        ):
            target = repo_root / rel_path
            self.assertTrue(target.exists(), f"Missing required path: {rel_path}")
        agents_text = (repo_root / "AGENTS.md").read_text(encoding="utf-8")
        self.assertIn("https://github.com/MaXiaoTiao1105/project.git", agents_text)


if __name__ == "__main__":
    unittest.main()
