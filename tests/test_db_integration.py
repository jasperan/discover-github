"""Live Oracle integration tests for db.py.

Skipped unless DISCOVER_GITHUB_TEST_DSN / _USER / _PASSWORD are set. Point them
at a scratch schema: the test creates the repo's tables, refuses to run if a
`repositories` table already exists, and drops everything it created.
"""
import os
import random
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db import DiscoverDB
from embeddings import EMBEDDING_DIM
from github_client import RepoMetadata

DSN = os.environ.get("DISCOVER_GITHUB_TEST_DSN")
USER = os.environ.get("DISCOVER_GITHUB_TEST_USER")
PASSWORD = os.environ.get("DISCOVER_GITHUB_TEST_PASSWORD")
TABLES = ["repo_categories", "generated_content", "repo_snapshots", "repositories"]


def _vec(rng):
    v = [rng.random() for _ in range(EMBEDDING_DIM)]
    norm = sum(x * x for x in v) ** 0.5
    return [x / norm for x in v]


def _meta(name, stars):
    now = datetime.now(timezone.utc)
    return RepoMetadata(
        full_name=name, owner="o", name=name.split("/")[1], description="d",
        url="u", homepage=None, language="Python", topics=["a"], stars=stars,
        created_at=now, pushed_at=now, updated_at=now, readme_content="readme " * 500,
    )


@unittest.skipUnless(DSN and USER and PASSWORD, "DISCOVER_GITHUB_TEST_* not set")
class DbIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = DiscoverDB(USER, PASSWORD, DSN)
        conn = cls.db.connect()
        try:
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) FROM user_tables WHERE table_name = 'REPOSITORIES'")
            if cur.fetchone()[0]:
                raise RuntimeError("refusing to run: schema already has a repositories table")
        finally:
            conn.close()
        cls.db.initialize_schema()

    @classmethod
    def tearDownClass(cls):
        conn = cls.db.connect()
        try:
            cur = conn.cursor()
            for t in TABLES:
                cur.execute(f"DROP TABLE {t} CASCADE CONSTRAINTS PURGE")
        finally:
            conn.close()
        cls.db.close()

    def test_upsert_similarity_snapshots_and_categories(self):
        rng = random.Random(1)
        v1, v2 = _vec(rng), _vec(rng)
        id1 = self.db.upsert_repo(_meta("o/one", 100), v1)
        self.assertEqual(self.db.upsert_repo(_meta("o/one", 150), v1), id1)
        self.db.upsert_repo(_meta("o/two", 5), v2)
        self.db.upsert_repo(_meta("o/noemb", 5), None)

        sims = self.db.find_similar(v1, limit=5, min_similarity=0.0)
        self.assertEqual([s["full_name"] for s in sims][0], "o/one")
        self.assertNotIn("o/noemb", [s["full_name"] for s in sims])
        self.assertEqual(self.db.is_duplicate(v1, 0.92, exclude_full_name="o/two"), "o/one")
        self.assertIsNone(self.db.is_duplicate(v1, 0.92, exclude_full_name="o/one"))

        # No earlier-day snapshot -> None, not 0 stars/day.
        self.db.record_snapshot(id1, 50.0)
        self.db.record_snapshot(id1, 50.0)  # same-day duplicate is tolerated
        self.assertIsNone(self.db.get_star_velocity("o/one"))

        conn = self.db.connect()
        try:
            cur = conn.cursor()
            cur.execute(
                "UPDATE repo_snapshots SET snapshot_date = TRUNC(SYSDATE) - 2, stars = 50 "
                "WHERE repo_id = :1", [id1])
            conn.commit()
        finally:
            conn.close()
        self.assertEqual(self.db.get_star_velocity("o/one"), 50.0)

        self.db.save_categories(id1, [{"category": "AI/ML", "confidence": 0.5}, {"category": "Web"}])
        self.db.save_categories(id1, [{"category": "AI/ML", "confidence": 0.9}])
        conn = self.db.connect()
        try:
            cur = conn.cursor()
            cur.execute("SELECT category, confidence FROM repo_categories ORDER BY 1")
            rows = [(c, float(x)) for c, x in cur.fetchall()]
        finally:
            conn.close()
        self.assertEqual(rows, [("AI/ML", 0.9), ("Web", 1.0)])


if __name__ == "__main__":
    unittest.main()
