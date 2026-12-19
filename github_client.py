"""
GitHub API client for discovering trending repositories.

Replaces the fragile Scrapy XPath spider with the GitHub REST API,
providing rich metadata (stars, forks, contributors, languages, topics)
that powers the breakout scoring engine and intelligent analysis.
"""

import os
import logging
import time
from datetime import datetime, timedelta, timezone
from dataclasses import dataclass, field
from typing import Optional

from github import Github, Auth
from github.GithubException import RateLimitExceededException, GithubException

logger = logging.getLogger(__name__)

# Discovery strategy definitions. Each entry fully parameterizes _search();
# discover.py and the CLI derive their choices from these keys, so the
# strategy knowledge lives in exactly one place.
STRATEGIES = {
    "trending": dict(date_field="created", since_days=1, min_stars=10, sort="stars"),
    "hot": dict(date_field="created", since_days=7, min_stars=50, sort="stars"),
    "surging": dict(date_field="pushed", since_days=30, min_stars=100, sort="updated"),
}


@dataclass
class RepoMetadata:
    """Rich metadata for a discovered repository."""
    full_name: str                    # e.g. "openai/whisper"
    owner: str
    name: str
    description: Optional[str]
    url: str
    homepage: Optional[str]
    language: Optional[str]
    topics: list[str] = field(default_factory=list)

    # Counts
    stars: int = 0
    forks: int = 0
    open_issues: int = 0
    watchers: int = 0
    subscribers: int = 0

    # Activity signals
    created_at: Optional[datetime] = None
    pushed_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    default_branch: str = "main"
    license_name: Optional[str] = None
    is_fork: bool = False
    is_archived: bool = False
    size_kb: int = 0

    # Computed during enrichment
    contributor_count: int = 0
    recent_commit_count: int = 0   # commits in last 7 days
    star_history_24h: int = 0      # approximate via stargazers page
    has_ci: bool = False           # .github/workflows exists
    readme_content: Optional[str] = None

    # Populated by the persistence layer during the pipeline
    db_id: Optional[int] = None
    embedding: Optional[list[float]] = None

    def age_days(self) -> int:
        if self.created_at:
            return (datetime.now(timezone.utc) - self.created_at).days
        return 0


class GitHubClient:
    """Client for discovering and enriching GitHub repository metadata."""

    def __init__(self, token: Optional[str] = None):
        """
        Initialize with optional GitHub Personal Access Token.
        Without a token, rate limit is 60 req/hr. With token: 5000 req/hr.
        """
        token = token or os.environ.get("GITHUB_TOKEN")
        if token:
            self.gh = Github(auth=Auth.Token(token))
        else:
            logger.warning("No GitHub token provided. Rate limit: 60 req/hr.")
            self.gh = Github()

    def _search(
        self,
        date_field: str,
        since_days: int,
        min_stars: int,
        sort: str,
        limit: int,
        language: Optional[str] = None,
    ) -> list[RepoMetadata]:
        """
        Run a GitHub repository search and map results to RepoMetadata.

        Uses the Search API ('<date_field>:>DATE stars:>=N sort:<sort>'),
        which is more reliable than scraping the trending page and gives
        us rich metadata for free.
        """
        since_date = (datetime.now(timezone.utc) - timedelta(days=since_days)).strftime("%Y-%m-%d")

        query_parts = [f"{date_field}:>{since_date}", f"stars:>={min_stars}"]
        if language:
            # Quote so multi-word languages ("Objective-C++", "Jupyter Notebook")
            # stay one qualifier instead of splitting the query.
            query_parts.append(f'language:"{language}"' if " " in language else f"language:{language}")

        query = " ".join(query_parts)
        logger.info(f"Searching GitHub: {query}")

        try:
            results = self.gh.search_repositories(query=query, sort=sort, order="desc")
        except RateLimitExceededException:
            logger.error("GitHub API rate limit exceeded. Provide a GITHUB_TOKEN.")
            return []
        except GithubException as e:
            logger.error(f"GitHub API error: {e}")
            return []

        repos = []
        try:
            for i, repo in enumerate(results):
                if i >= limit:
                    break
                repos.append(self._extract_metadata(repo))
        except RateLimitExceededException:
            logger.error("GitHub API rate limit hit mid-search; returning partial results.")
        except GithubException as e:
            logger.error(f"GitHub API error during search: {e}")

        logger.info(f"Discovered {len(repos)} repositories")
        return repos

    def search(
        self,
        strategy: str,
        limit: int = 25,
        language: Optional[str] = None,
    ) -> list[RepoMetadata]:
        """
        Discover repositories using a named strategy from STRATEGIES.

        - trending: recently created repos gaining stars (default)
        - hot:      repos created in the last 7 days with the most stars
        - surging:  established repos with recent push activity
        """
        params = STRATEGIES[strategy]
        return self._search(limit=limit, language=language, **params)

    # Longest rate-limit wait (seconds) we are willing to sit through per attempt.
    MAX_RATE_LIMIT_WAIT = 120

    def enrich_repo(self, meta: RepoMetadata, max_attempts: int = 3) -> RepoMetadata:
        """
        Enrich a RepoMetadata with additional API calls:
        - Contributor count
        - Recent commit count (last 7 days)
        - CI detection
        - README content (using correct default branch)

        On a rate limit, waits for the window to reset if that is short,
        otherwise gives up and returns the metadata un-enriched.
        """
        for attempt in range(1, max_attempts + 1):
            try:
                self._enrich_once(meta)
                return meta
            except RateLimitExceededException:
                wait = self._seconds_until_reset()
                if attempt == max_attempts or wait > self.MAX_RATE_LIMIT_WAIT:
                    logger.error(
                        f"Rate limit exceeded enriching {meta.full_name} "
                        f"(reset in {wait}s); leaving it un-enriched"
                    )
                    return meta
                logger.warning(
                    f"Rate limit hit enriching {meta.full_name}; "
                    f"waiting {wait}s (attempt {attempt}/{max_attempts})"
                )
                time.sleep(wait)
            except GithubException as e:
                logger.warning(f"Error enriching {meta.full_name}: {e}")
                return meta
        return meta

    def _seconds_until_reset(self) -> int:
        """Seconds until the core rate-limit window resets (at least 1)."""
        try:
            reset = self.gh.get_rate_limit().core.reset
            if reset.tzinfo is None:
                reset = reset.replace(tzinfo=timezone.utc)
            return max(1, int((reset - datetime.now(timezone.utc)).total_seconds()) + 1)
        except Exception:
            return self.MAX_RATE_LIMIT_WAIT + 1

    def _enrich_once(self, meta: RepoMetadata) -> None:
        """One enrichment pass. Rate-limit errors propagate; other per-call
        API errors degrade that single field to its default."""
        repo = self.gh.get_repo(meta.full_name)

        # Contributor count (paginated, cap at 500 to save API calls)
        try:
            meta.contributor_count = min(repo.get_contributors().totalCount, 500)
        except RateLimitExceededException:
            raise
        except GithubException:
            meta.contributor_count = 0

        # Recent commits (last 7 days)
        since = datetime.now(timezone.utc) - timedelta(days=7)
        try:
            meta.recent_commit_count = min(repo.get_commits(since=since).totalCount, 1000)
        except RateLimitExceededException:
            raise
        except GithubException:
            meta.recent_commit_count = 0

        # CI detection
        try:
            repo.get_contents(".github/workflows")
            meta.has_ci = True
        except RateLimitExceededException:
            raise
        except GithubException:
            meta.has_ci = False

        # README content (uses correct default branch automatically)
        try:
            readme = repo.get_readme()
            meta.readme_content = readme.decoded_content.decode("utf-8", errors="replace")
        except RateLimitExceededException:
            raise
        except GithubException:
            meta.readme_content = None

    def _extract_metadata(self, repo) -> RepoMetadata:
        """Extract RepoMetadata from a PyGithub Repository object."""
        return RepoMetadata(
            full_name=repo.full_name,
            owner=repo.owner.login,
            name=repo.name,
            description=repo.description,
            url=repo.html_url,
            homepage=repo.homepage,
            language=repo.language,
            topics=repo.topics or [],
            stars=repo.stargazers_count,
            forks=repo.forks_count,
            open_issues=repo.open_issues_count,
            watchers=repo.watchers_count,
            subscribers=repo.subscribers_count,
            created_at=repo.created_at.replace(tzinfo=timezone.utc) if repo.created_at else None,
            pushed_at=repo.pushed_at.replace(tzinfo=timezone.utc) if repo.pushed_at else None,
            updated_at=repo.updated_at.replace(tzinfo=timezone.utc) if repo.updated_at else None,
            default_branch=repo.default_branch,
            license_name=repo.license.name if repo.license else None,
            is_fork=repo.fork,
            is_archived=repo.archived,
            size_kb=repo.size,
        )

    def close(self):
        self.gh.close()
