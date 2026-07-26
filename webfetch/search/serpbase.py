"""
SerpBase (Google Search) adapter.

Requires a SerpBase API key: https://serpbase.dev
Set via env var SERPBASE_API_KEY or pass directly to the constructor.

Free tier: 100 queries on signup. Paid: $0.30/1k queries.
Recommended for projects that need Google result quality without scraping
maintenance - returns the same structured data as Serper at a lower price point.
"""

import os

import requests

from webfetch.search.base import AbstractSearchAdapter, SearchResult

_SERPBASE_API_URL = "https://api.serpbase.dev/google/search"


class SerpBaseSearchAdapter(AbstractSearchAdapter):
    """Search adapter backed by SerpBase (Google Search).

    Args:
        api_key: SerpBase API key. Defaults to SERPBASE_API_KEY env var.
        country: 2-letter country code for result localisation, e.g. "us".
        language: Language code for results, e.g. "en".
        timeout: Seconds before the request times out.

    Raises:
        ValueError: If no API key is provided or found in the environment.
    """

    def __init__(
        self,
        api_key: str | None = None,
        country: str = "us",
        language: str = "en",
        timeout: int = 10,
    ) -> None:
        resolved_key = api_key or os.environ.get("SERPBASE_API_KEY")
        if not resolved_key:
            raise ValueError(
                "SerpBase API key required. Pass api_key= or set SERPBASE_API_KEY env var."
            )
        self._api_key = resolved_key
        self._country = country
        self._language = language
        self._timeout = timeout

    def search(self, query: str, n_results: int = 10) -> list[SearchResult]:
        """Run a Google search via SerpBase and return the top results.

        Args:
            query: The search query string.
            n_results: Maximum number of results to return (SerpBase max is 100).

        Returns:
            A list of SearchResult objects ordered by relevance (rank=1 is best).
        """
        response = requests.get(
            _SERPBASE_API_URL,
            params={
                "q": query,
                "num": min(n_results, 100),
                "api_key": self._api_key,
                "gl": self._country,
                "hl": self._language,
            },
            timeout=self._timeout,
        )
        response.raise_for_status()

        organic = response.json().get("organic_results", [])

        return [
            SearchResult(
                url=hit["link"],
                title=hit["title"],
                snippet=hit.get("snippet", ""),
                rank=i + 1,
            )
            for i, hit in enumerate(organic)
        ]

    @property
    def provider_name(self) -> str:
        return "serpbase"
