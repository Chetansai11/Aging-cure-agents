"""
Tests for PubMed and ClinicalTrials.gov API clients using respx (httpx mocking).
"""

import httpx
import respx

from src.external_apis.clinical_trials_gov import ClinicalTrialsGovClient
from src.external_apis.pubmed import PubMedClient

# ---------------------------------------------------------------------------
# ClinicalTrials.gov
# ---------------------------------------------------------------------------

class TestClinicalTrialsGovClient:
    """Tests for ClinicalTrialsGovClient.search()."""

    @respx.mock
    def test_search_returns_studies(self):
        payload = {
            "studies": [
                {
                    "protocolSection": {
                        "identificationModule": {"nctId": "NCT00000001", "briefTitle": "Aging Trial Alpha"},
                        "conditionsModule": {"conditions": ["aging", "sarcopenia"]},
                    }
                },
                {
                    "protocolSection": {
                        "identificationModule": {"nctId": "NCT00000002", "briefTitle": "Aging Trial Beta"},
                        "conditionsModule": {"conditions": ["aging"]},
                    }
                },
            ]
        }
        respx.get("https://clinicaltrials.gov/api/v2/studies").mock(
            return_value=httpx.Response(200, json=payload),
        )

        client = ClinicalTrialsGovClient()
        results = client.search("aging", count=5)

        assert len(results) == 2
        assert results[0]["nct_id"] == "NCT00000001"
        assert results[0]["brief_title"] == "Aging Trial Alpha"
        assert results[0]["conditions"] == ["aging", "sarcopenia"]
        assert results[0]["source"] == "ClinicalTrials.gov"
        assert results[1]["nct_id"] == "NCT00000002"

    @respx.mock
    def test_search_empty_response(self):
        respx.get("https://clinicaltrials.gov/api/v2/studies").mock(
            return_value=httpx.Response(200, json={"studies": []}),
        )
        client = ClinicalTrialsGovClient()
        assert client.search("nonexistent") == []

    @respx.mock
    def test_search_no_studies_key(self):
        respx.get("https://clinicaltrials.gov/api/v2/studies").mock(
            return_value=httpx.Response(200, json={}),
        )
        client = ClinicalTrialsGovClient()
        assert client.search("aging") == []

    @respx.mock
    def test_search_http_error_returns_empty(self):
        respx.get("https://clinicaltrials.gov/api/v2/studies").mock(
            return_value=httpx.Response(500, text="Internal Server Error"),
        )
        client = ClinicalTrialsGovClient(max_retries=0)
        results = client.search("aging")
        assert results == []

    @respx.mock
    def test_search_respects_count_limit(self):
        studies = [
            {
                "protocolSection": {
                    "identificationModule": {"nctId": f"NCT{i:08d}", "briefTitle": f"Trial {i}"},
                    "conditionsModule": {"conditions": ["aging"]},
                }
            }
            for i in range(10)
        ]
        respx.get("https://clinicaltrials.gov/api/v2/studies").mock(
            return_value=httpx.Response(200, json={"studies": studies}),
        )
        client = ClinicalTrialsGovClient()
        results = client.search("aging", count=3)
        assert len(results) == 3

    @respx.mock
    def test_search_missing_fields_handled(self):
        payload = {
            "studies": [{"protocolSection": {}}]
        }
        respx.get("https://clinicaltrials.gov/api/v2/studies").mock(
            return_value=httpx.Response(200, json=payload),
        )
        client = ClinicalTrialsGovClient()
        results = client.search("aging")
        assert len(results) == 1
        assert results[0]["nct_id"] is None
        assert results[0]["brief_title"] is None
        assert results[0]["conditions"] == []


# ---------------------------------------------------------------------------
# PubMed
# ---------------------------------------------------------------------------

class TestPubMedClient:
    """Tests for PubMedClient.search()."""

    @respx.mock
    def test_search_returns_articles(self):
        respx.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi").mock(
            return_value=httpx.Response(200, json={
                "esearchresult": {"idlist": ["12345", "67890"]}
            }),
        )
        respx.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi").mock(
            return_value=httpx.Response(200, text="Abstract content for aging research..."),
        )

        client = PubMedClient(requests_per_second=0)
        results = client.search("aging therapy", max_results=5)

        assert len(results) == 2
        assert results[0]["pmid"] == "12345"
        assert results[0]["source"] == "PubMed"
        assert "Abstract content" in results[0]["snippet"]

    @respx.mock
    def test_search_empty_id_list(self):
        respx.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi").mock(
            return_value=httpx.Response(200, json={
                "esearchresult": {"idlist": []}
            }),
        )
        client = PubMedClient(requests_per_second=0)
        assert client.search("nothing") == []

    @respx.mock
    def test_search_esearch_failure_returns_empty(self):
        respx.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi").mock(
            return_value=httpx.Response(503, text="Service Unavailable"),
        )
        client = PubMedClient(requests_per_second=0, max_retries=0)
        assert client.search("aging") == []

    @respx.mock
    def test_search_efetch_failure_still_returns_ids(self):
        respx.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi").mock(
            return_value=httpx.Response(200, json={
                "esearchresult": {"idlist": ["11111"]}
            }),
        )
        respx.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi").mock(
            return_value=httpx.Response(500, text="Error"),
        )

        client = PubMedClient(requests_per_second=0, max_retries=0)
        results = client.search("aging")
        assert len(results) == 1
        assert results[0]["pmid"] == "11111"
        assert results[0]["snippet"] == ""

    @respx.mock
    def test_search_uses_cache_on_second_call(self):
        esearch_route = respx.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi").mock(
            return_value=httpx.Response(200, json={
                "esearchresult": {"idlist": ["99999"]}
            }),
        )
        efetch_route = respx.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi").mock(
            return_value=httpx.Response(200, text="Cached abstract text"),
        )

        client = PubMedClient(requests_per_second=0, cache_ttl_seconds=3600)
        r1 = client.search("aging cache test")
        r2 = client.search("aging cache test")

        assert r1[0]["snippet"] == r2[0]["snippet"]
        assert esearch_route.call_count == 2
        assert efetch_route.call_count == 1

    @respx.mock
    def test_search_429_rate_limit_backoff(self):
        call_count = 0

        def side_effect(request):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return httpx.Response(429, text="Rate limited", headers={"Retry-After": "0"})
            return httpx.Response(200, json={"esearchresult": {"idlist": ["55555"]}})

        respx.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi").mock(side_effect=side_effect)
        respx.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi").mock(
            return_value=httpx.Response(200, text="After retry"),
        )

        client = PubMedClient(
            requests_per_second=0,
            backoff_min_seconds=0.01,
            backoff_max_seconds=0.05,
        )
        results = client.search("aging retry")
        assert len(results) == 1
        assert call_count == 2
