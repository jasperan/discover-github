import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from github.GithubException import RateLimitExceededException

import embeddings
from analyzer import RepoAnalyzer
from db import DiscoverDB
from github_client import GitHubClient, RepoMetadata


def _meta():
    return RepoMetadata(full_name="a/b", owner="a", name="b", description="d",
                        url="u", homepage=None, language=None)


def _rate_limit():
    return RateLimitExceededException(403, {}, {})


class EmbeddingTests(unittest.TestCase):
    def test_empty_text_has_no_embedding(self):
        self.assertIsNone(embeddings.generate_embedding(""))
        self.assertIsNone(embeddings.generate_embedding("```code``` https://x.y"))

    def test_preprocessing_input_is_bounded(self):
        seen = []
        real = embeddings._preprocess_for_embedding

        def spy(text):
            seen.append(len(text))
            return real(text)

        model = mock.Mock()
        model.encode.return_value.tolist.return_value = [0.0]
        with mock.patch.object(embeddings, "_model", model), \
                mock.patch.object(embeddings, "_preprocess_for_embedding", spy):
            embeddings.generate_embedding("![" * 50000, max_chars=2000)
        self.assertEqual(seen, [2000 * embeddings._PREPROCESS_WINDOW])


class FindSimilarTests(unittest.TestCase):
    def test_none_embedding_returns_empty_without_db(self):
        db = DiscoverDB("u", "p", "d")
        with mock.patch.object(db, "connect", side_effect=AssertionError("no DB")):
            self.assertEqual(db.find_similar(None), [])
            self.assertIsNone(db.is_duplicate(None))


class EnrichTests(unittest.TestCase):
    def _client(self):
        c = GitHubClient.__new__(GitHubClient)
        c.gh = mock.Mock()
        return c

    def test_rate_limit_in_sub_call_is_not_swallowed_as_zeros(self):
        c = self._client()
        repo = c.gh.get_repo.return_value
        repo.get_contributors.side_effect = _rate_limit()
        reset = datetime.now(timezone.utc) + timedelta(seconds=1000)
        c.gh.get_rate_limit.return_value.core.reset = reset
        meta = _meta()
        meta.contributor_count = 7
        with mock.patch("github_client.time.sleep") as sleep:
            c.enrich_repo(meta)
        sleep.assert_not_called()  # reset too far away: give up, don't hang
        self.assertEqual(meta.contributor_count, 7)  # untouched, not zeroed

    def test_short_rate_limit_waits_then_succeeds(self):
        c = self._client()
        repo = c.gh.get_repo.return_value
        calls = {"n": 0}

        def contributors():
            calls["n"] += 1
            if calls["n"] == 1:
                raise _rate_limit()
            return mock.Mock(totalCount=12)

        repo.get_contributors.side_effect = contributors
        repo.get_commits.return_value.totalCount = 3
        repo.get_readme.return_value.decoded_content = b"hello"
        c.gh.get_rate_limit.return_value.core.reset = (
            datetime.now(timezone.utc) + timedelta(seconds=5))
        meta = _meta()
        with mock.patch("github_client.time.sleep") as sleep:
            c.enrich_repo(meta)
        sleep.assert_called_once()
        self.assertEqual(meta.contributor_count, 12)
        self.assertEqual(meta.readme_content, "hello")


class ParseAnalysisTests(unittest.TestCase):
    def test_wrong_json_types_are_dropped(self):
        a = RepoAnalyzer.__new__(RepoAnalyzer)
        out = a._parse_analysis(
            "a/b",
            '{"one_liner": "hi", "key_features": "abc", "categories": ["AI/ML", 3], '
            '"problem_solved": ["x"]}',
        )
        self.assertEqual(out.one_liner, "hi")
        self.assertEqual(out.key_features, [])
        self.assertEqual(out.categories, ["AI/ML", "3"])
        self.assertEqual(out.problem_solved, "")


if __name__ == "__main__":
    unittest.main()
