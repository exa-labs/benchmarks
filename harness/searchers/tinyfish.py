"""TinyFish Search adapter.

GET https://api.search.tinyfish.ai with an ``X-API-Key`` header. The API returns
up to 10 ranked results with title, URL and snippet and takes no count
parameter, so results are sliced to ``num_results``. Cost is left unknown.

API reference: https://docs.tinyfish.ai/tinysearch/api/search
"""

import asyncio
import os
import time
from typing import Any

import httpx

from .base import Searcher, SearchResponse, SearchResult

TINYFISH_SEARCH_URL = "https://api.search.tinyfish.ai"
# The API rejects queries over 2,000 characters.
_MAX_CHARS = 2000
_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})


def parse_results(data: dict[str, Any]) -> list[SearchResult]:
    results = []
    for row in data.get("results") or []:
        if not isinstance(row, dict) or not row.get("url"):
            continue
        metadata: dict[str, Any] = {"rank": len(results)}
        for key in ("site_name", "date", "publisher"):
            if row.get(key):
                metadata["published_date" if key == "date" else key] = row[key]
        results.append(
            SearchResult(
                url=row["url"],
                title=row.get("title") or "",
                text=row.get("snippet") or "",
                metadata=metadata,
            )
        )
    return results


class TinyFishSearcher(Searcher):
    name = "tinyfish"

    def __init__(
        self,
        api_key: str | None = None,
        timeout: float = 60.0,
        max_attempts: int = 3,
        **tinyfish_args: Any,
    ):
        key = api_key or os.getenv("TINYFISH_API_KEY")
        if not key:
            raise ValueError("TinyFish API key required - set TINYFISH_API_KEY or pass api_key")
        self.api_key = key
        self.max_attempts = max_attempts
        self.tinyfish_args = tinyfish_args
        self._client = httpx.AsyncClient(timeout=timeout)

    def search_params(self, query: str) -> dict[str, Any]:
        return {"query": query[:_MAX_CHARS], **self.tinyfish_args}

    async def search(self, query: str, num_results: int = 10) -> list[SearchResult]:
        return (await self.run(query, num_results)).results

    async def run(
        self,
        query: str,
        num_results: int = 10,
        *,
        objective: str | None = None,
        search_queries: list[str] | None = None,
    ) -> SearchResponse:
        del objective, search_queries
        start = time.perf_counter()
        params = self.search_params(query)
        data = await self._request_with_retry(params)
        return SearchResponse(
            results=parse_results(data)[:num_results],
            cost_usd=None,
            latency_ms=(time.perf_counter() - start) * 1000,
            queries=[params["query"]],
        )

    async def _request_with_retry(self, params: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "Accept": "application/json",
            "X-API-Key": self.api_key,
            "X-TF-Client-Name": "exa-benchmarks",
        }
        for attempt in range(self.max_attempts):
            try:
                response = await self._client.get(
                    TINYFISH_SEARCH_URL, headers=headers, params=params
                )
            except (httpx.TimeoutException, httpx.TransportError):
                if attempt == self.max_attempts - 1:
                    raise
                await asyncio.sleep(2**attempt)
                continue
            if response.is_success:
                return response.json()
            if response.status_code in _RETRY_STATUSES and attempt < self.max_attempts - 1:
                await asyncio.sleep(2**attempt)
                continue
            raise httpx.HTTPStatusError(
                f"TinyFish API error {response.status_code}: {response.text[:500]}",
                request=response.request,
                response=response,
            )
        raise AssertionError("unreachable")

    async def close(self):
        await self._client.aclose()
