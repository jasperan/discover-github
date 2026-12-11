"""Offline runs of the discover.py CLI with GitHub, Oracle and the embedder stubbed.

Pins the on-disk output layout, that the schema is created before any other DB use,
and that the configured GitHub token reaches the client.
"""
import json
import logging
import re
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import discover
from github_client import RepoMetadata

REPO_FILES = {
    "twitter_thread.txt", "linkedin_post.txt", "newsletter_entry.md",
    "discord_embed.json", "blog_post.md", "analysis.json",
}


def _meta(full_name):
    owner, name = full_name.split("/")
    now = datetime.now(timezone.utc)
    return RepoMetadata(
        full_name=full_name, owner=owner, name=name, description="A widget toolkit for tests",
        url=f"https://github.com/{full_name}", homepage=None, language="Python",
        topics=["a", "b", "c"], stars=120, forks=12, created_at=now, pushed_at=now,
        updated_at=now, readme_content="# Widgets\n\nBuild widgets quickly.",
    )


class PipelineTests(unittest.TestCase):
    def setUp(self):
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.out = self.tmp / "outputs"

    def _run(self, *argv, repos=("octo/widget",), config="github_token: ''\n"):
        gh, db = mock.MagicMock(), mock.MagicMock()
        gh.search.return_value = [_meta(name) for name in repos]
        db.is_duplicate.return_value = None
        db.get_star_velocity.return_value = None
        db.find_similar.return_value = []
        db.upsert_repo.return_value = 1
        db.get_repo_count.return_value = len(repos)
        cfg = self.tmp / "config.yaml"
        cfg.write_text(config)
        cli = ["discover.py", "--config", str(cfg), "--output-dir", str(self.out),
               "--skip-analysis", *argv]
        with mock.patch.object(discover, "GitHubClient", return_value=gh) as gh_cls, \
                mock.patch.object(discover, "DiscoverDB", return_value=db), \
                mock.patch.object(discover, "setup_logging"), \
                mock.patch.object(discover, "generate_embedding", return_value=[0.1] * 384), \
                mock.patch.object(discover.time, "sleep"), \
                mock.patch.object(sys, "argv", cli):
            discover.main()
        return gh_cls, gh, db

    def test_default_run_writes_the_documented_layout(self):
        self._run(repos=("octo/widget", "acme/gadget"))
        for repo_dir in ("octo__widget", "acme__gadget"):
            self.assertEqual({p.name for p in (self.out / repo_dir).iterdir()}, REPO_FILES)
        aggregates = sorted(p.name for p in self.out.iterdir() if p.is_file())
        self.assertEqual(len(aggregates), 2, aggregates)
        self.assertRegex(aggregates[0], r"^newsletter_\d{4}-\d{2}-\d{2}\.md$")
        self.assertRegex(aggregates[1], r"^report_\d{4}-\d{2}-\d{2}\.md$")
        analysis = json.loads((self.out / "octo__widget" / "analysis.json").read_text())
        self.assertEqual(analysis["full_name"], "octo/widget")
        self.assertIn(analysis["score"]["tier"], "SABCD")

    def test_format_option_limits_output_to_the_chosen_formats(self):
        self._run("--format", "linkedin")
        self.assertEqual(
            {p.name for p in (self.out / "octo__widget").iterdir()},
            {"linkedin_post.txt", "analysis.json"},
        )
        self.assertFalse(any(re.match(r"newsletter_", p.name) for p in self.out.iterdir()))

    def test_schema_is_created_before_any_other_db_use(self):
        _, _, db = self._run()
        self.assertGreater(len(db.method_calls), 1)
        self.assertEqual(db.method_calls[0], mock.call.initialize_schema())

    def test_github_token_comes_from_config(self):
        gh_cls, _, _ = self._run(config="github_token: from-config\n")
        gh_cls.assert_called_once_with(token="from-config")


if __name__ == "__main__":
    unittest.main()
