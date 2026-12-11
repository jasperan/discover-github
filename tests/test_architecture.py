"""Contract checks for facts the agent instructions used to state in prose.

Offline and fast: scoring weights and tiers, CLI choices and defaults, the content-format
registry, the config template, the DB schema and the GitHub token lookup.
"""
import ast
import contextlib
import dataclasses
import io
import logging
import math
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import oracledb
import yaml

import content_formatter
import db
import discover
import github_client
import scoring
from analyzer import RepoAnalysis
from embeddings import EMBEDDING_DIM
from github_client import GitHubClient, RepoMetadata

SIGNALS = [
    "star_velocity", "freshness", "community_health",
    "adoption_signal", "activity_momentum", "documentation_quality",
]


def _doc_meta(readme_chars=0, license_name=None, topics=(), description=None):
    """Metadata whose only scoring input is documentation quality."""
    return RepoMetadata(
        full_name="o/r", owner="o", name="r", description=description, url="u",
        homepage=None, language=None, topics=list(topics), license_name=license_name,
        readme_content="x" * readme_chars or None,
    )


class ScoringContractTests(unittest.TestCase):
    def test_six_signals_weighted_to_one(self):
        fields = [f.name for f in dataclasses.fields(scoring.ScoreBreakdown)]
        self.assertEqual(
            sorted(scoring.WEIGHTS), sorted(f for f in fields if f not in ("total", "tier", "flags"))
        )
        self.assertEqual(sorted(scoring.WEIGHTS), sorted(SIGNALS))
        self.assertTrue(math.isclose(sum(scoring.WEIGHTS.values()), 1.0))

    def test_tier_boundaries(self):
        # With every other weight zeroed, the total equals the documentation score, which is
        # built from integer steps, so totals can sit exactly on a tier boundary.
        only_docs = {k: float(k == "documentation_quality") for k in scoring.WEIGHTS}
        cases = [
            (80, "S", _doc_meta(5000, "MIT", [], "d" * 20)),
            (75, "A", _doc_meta(5000, "MIT", "abc")),
            (65, "A", _doc_meta(5000, "MIT", [], "short")),
            (60, "B", _doc_meta(5000, None, "abc", "short")),
            (50, "B", _doc_meta(5000, None, "abc")),
            (45, "C", _doc_meta(1000, "MIT")),
            (35, "C", _doc_meta(0, "MIT", ["a"])),
            (30, "D", _doc_meta(5000)),
            (0, "D", _doc_meta()),
            (100, "S", _doc_meta(5000, "MIT", "abc", "d" * 20)),
        ]
        with mock.patch.dict(scoring.WEIGHTS, only_docs):
            for total, tier, meta in cases:
                with self.subTest(total=total):
                    got = scoring.compute_breakout_score(meta)
                    self.assertEqual((got.total, got.tier), (total, tier))

    def test_scores_stay_within_0_100(self):
        now = scoring.datetime.now(scoring.timezone.utc)
        maxed = RepoMetadata(
            full_name="o/r", owner="o", name="r", description="d" * 40, url="u",
            homepage="h", language="Python", topics=["a", "b", "c"], stars=10**7,
            forks=10**6, open_issues=10, subscribers=10**4, created_at=now, pushed_at=now,
            license_name="MIT", contributor_count=500, recent_commit_count=1000, has_ci=True,
            readme_content="x" * 6000,
        )
        for meta, velocity in ((maxed, 10**6), (_doc_meta(), None), (_doc_meta(), -50.0)):
            score = scoring.compute_breakout_score(meta, velocity)
            for name in ("total", *SIGNALS):
                self.assertTrue(0 <= getattr(score, name) <= 100, (name, getattr(score, name)))
        self.assertEqual(scoring.compute_breakout_score(maxed, 10**6).tier, "S")


class CliContractTests(unittest.TestCase):
    def _parse(self, *argv):
        with mock.patch.object(sys, "argv", ["discover.py", *argv]), \
                mock.patch.object(discover, "run_pipeline") as run, \
                contextlib.redirect_stderr(io.StringIO()):
            discover.main()
        return run.call_args.args[0]

    def test_strategy_choices_come_from_strategies_plus_all(self):
        self.assertEqual(set(github_client.STRATEGIES), {"trending", "hot", "surging"})
        for strategy in [*github_client.STRATEGIES, "all"]:
            self.assertEqual(self._parse("--strategy", strategy).strategy, strategy)
        with self.assertRaises(SystemExit) as cm:
            self._parse("--strategy", "rising")
        self.assertEqual(cm.exception.code, 2)

    def test_defaults_are_the_documented_full_run(self):
        args = self._parse()
        self.assertEqual(
            (args.strategy, args.language, args.limit, args.skip_analysis, args.verbose,
             args.output_dir, args.config),
            ("trending", None, 25, False, False, "outputs", "config.yaml"),
        )

    def test_documented_invocations_parse(self):
        hot = self._parse("--strategy", "hot", "--language", "python", "--limit", "15")
        self.assertEqual((hot.strategy, hot.language, hot.limit), ("hot", "python", 15))
        wide = self._parse("--strategy", "all", "--limit", "30")
        self.assertEqual((wide.strategy, wide.limit), ("all", 30))
        fast = self._parse("--skip-analysis", "--format", "linkedin")
        self.assertTrue(fast.skip_analysis)
        verbose = self._parse("--strategy", "all", "--limit", "50", "-v")
        self.assertTrue(verbose.verbose)


class ContentFormatContractTests(unittest.TestCase):
    FILES = {
        "twitter": "twitter_thread.txt",
        "linkedin": "linkedin_post.txt",
        "newsletter": "newsletter_entry.md",
        "discord": "discord_embed.json",
        "blog": "blog_post.md",
    }

    def test_one_file_per_format(self):
        registry = {k: v[0] for k, v in content_formatter.CONTENT_FORMATS.items()}
        self.assertEqual(registry, self.FILES)
        self.assertEqual(content_formatter.ALL_FORMATS, list(self.FILES))

    def test_every_format_renders_and_unknown_is_rejected(self):
        meta = _doc_meta(5000, "MIT", "abc", "d" * 30)
        analysis = RepoAnalysis(repo_full_name="o/r", one_liner="Does a thing")
        score = scoring.compute_breakout_score(meta)
        for fmt in self.FILES:
            text = content_formatter.build_repo_content(fmt, meta, analysis, score)
            self.assertTrue(text.strip(), fmt)
        with self.assertRaises(ValueError):
            content_formatter.build_repo_content("mastodon", meta, analysis, score)


class ConfigTemplateContractTests(unittest.TestCase):
    @staticmethod
    def _keys_read_by_code():
        readers = {"discover.py": {"config"}, "analyzer.py": {"config_data"}}
        keys = set()
        for filename, names in readers.items():
            for node in ast.walk(ast.parse((ROOT / filename).read_text())):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "get" and isinstance(node.func.value, ast.Name)
                        and node.func.value.id in names and node.args
                        and isinstance(node.args[0], ast.Constant)):
                    keys.add(node.args[0].value)
                elif (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
                        and node.value.id in names and isinstance(node.slice, ast.Constant)):
                    keys.add(node.slice.value)
        return keys

    def test_example_config_documents_exactly_the_keys_the_code_reads(self):
        example = yaml.safe_load((ROOT / "config.example.yaml").read_text())
        self.assertIsInstance(example, dict)
        self.assertEqual(set(example), self._keys_read_by_code())


class DbSchemaContractTests(unittest.TestCase):
    def test_ddl_creates_every_table_with_the_shared_embedding_width(self):
        ddl = "\n".join(db.DDL_STATEMENTS)
        for table in ("repositories", "repo_snapshots", "generated_content", "repo_categories"):
            self.assertIn(f"CREATE TABLE {table} (", ddl)
        self.assertIn(f"VECTOR({EMBEDDING_DIM}, FLOAT32)", ddl)

    def test_schema_init_is_safe_to_repeat(self):
        conn = mock.MagicMock()
        cur = conn.cursor.return_value
        exists = oracledb.DatabaseError(types.SimpleNamespace(code=955, message="name in use"))
        cur.execute.side_effect = exists
        database = db.DiscoverDB("u", "p", "dsn")
        with mock.patch.object(database, "connect", return_value=conn), \
                mock.patch.object(db, "logger") as log:
            database.initialize_schema()
        self.assertEqual(cur.execute.call_count, len(db.DDL_STATEMENTS))
        log.warning.assert_not_called()  # "already exists" is skipped, not reported
        conn.commit.assert_called_once_with()
        conn.close.assert_called_once_with()


class GitHubTokenContractTests(unittest.TestCase):
    def setUp(self):
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)
        patchers = [mock.patch.object(github_client, "Github"), mock.patch.object(github_client, "Auth")]
        self.gh_cls, self.auth = (p.start() for p in patchers)
        for p in patchers:
            self.addCleanup(p.stop)

    def _client(self, token=None, env_token=None):
        env = {k: v for k, v in os.environ.items() if k != "GITHUB_TOKEN"}
        if env_token:
            env["GITHUB_TOKEN"] = env_token
        with mock.patch.dict(os.environ, env, clear=True):
            return GitHubClient(token=token)

    def test_explicit_token_wins_over_environment(self):
        self._client(token="from-config", env_token="from-env")
        self.auth.Token.assert_called_once_with("from-config")
        self.gh_cls.assert_called_once_with(auth=self.auth.Token.return_value)

    def test_environment_token_is_the_fallback(self):
        self._client(env_token="from-env")
        self.auth.Token.assert_called_once_with("from-env")
        self.gh_cls.assert_called_once_with(auth=self.auth.Token.return_value)

    def test_runs_unauthenticated_without_any_token(self):
        self._client(token="")
        self.auth.Token.assert_not_called()
        self.gh_cls.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
