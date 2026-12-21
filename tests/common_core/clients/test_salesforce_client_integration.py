"""Integration tests for the Salesforce client against a live Salesforce org.

Configured via ``SALESFORCE_*`` env vars. Auto-skips when they are unset.
"""

# standard library
import os

# third party
import pytest

# local
from common_core.clients import salesforce_client


# Disable on-disk OAuth token caching for this module so that auth is exercised
# end-to-end on every run.
@pytest.fixture(autouse=True)
def _disable_token_cache(monkeypatch):
    monkeypatch.setenv("TOKEN_CACHE_ENABLED", "false")


def _env(*names: str, default: str = "") -> str:
    """Return the first env var with a non-empty value, else the default."""
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return default


@pytest.fixture
def oauth_config():
    """Build an OAuthConfig from the SALESFORCE_* env vars.

    Auto-skips when any required credential is unset, so the module is safe
    to include in the default test runs that don't have Salesforce secrets.
    """
    username = _env("ODBC_SALESFORCE_USERNAME", "SALESFORCE_USERNAME")
    password = _env("ODBC_SALESFORCE_PASSWORD", "SALESFORCE_PASSWORD")
    consumer_key = _env("ODBC_SALESFORCE_CONSUMER_KEY", "SALESFORCE_CONSUMER_KEY")
    consumer_secret = _env(
        "ODBC_SALESFORCE_CONSUMER_SECRET", "SALESFORCE_CONSUMER_SECRET"
    )
    if not all([username, password, consumer_key, consumer_secret]):
        pytest.skip(
            "Salesforce credentials not set. Provide SALESFORCE_USERNAME, "
            "SALESFORCE_PASSWORD, SALESFORCE_CONSUMER_KEY, and "
            "SALESFORCE_CONSUMER_SECRET (or their ODBC_SALESFORCE_* aliases)."
        )
    security_token = _env("ODBC_SALESFORCE_SECURITY_TOKEN", "SALESFORCE_SECURITY_TOKEN")
    login_url = _env(
        "ODBC_SALESFORCE_LOGIN_URL",
        "SALESFORCE_LOGIN_URL",
        default="https://login.salesforce.com",
    )
    return salesforce_client.build_salesforce_oauth_config(
        consumer_key=consumer_key,
        consumer_secret=consumer_secret,
        username=username,
        password=password,
        security_token=security_token,
        login_url=login_url,
    )


def test_make_session_authenticates_against_dev_org(oauth_config):
    """OAuth flow round-trips and returns a usable Salesforce session."""
    sf = salesforce_client.make_session(oauth_config)
    assert sf.base_url.startswith("https://")
    assert "/services/data/v" in sf.base_url


def test_query_standard_sobject(oauth_config):
    """Standard REST API SOQL works against a stable seed object (Organization)."""
    rows = salesforce_client.query(
        oauth_config,
        "SELECT Id, Name, OrganizationType FROM Organization LIMIT 1",
    )
    assert len(rows) == 1
    assert "Id" in rows[0]
    assert "Name" in rows[0]
    # Ensure the synthetic 'attributes' wrapper was stripped.
    assert "attributes" not in rows[0]


def test_tooling_query_returns_flow_definitions(oauth_config):
    """Tooling API SOQL works and returns the expected projection."""
    rows = salesforce_client.tooling_query(
        oauth_config,
        "SELECT Id, DeveloperName FROM FlowDefinition LIMIT 5",
    )
    # The dev org may or may not have flows; assert shape, not count.
    assert isinstance(rows, list)
    for row in rows:
        assert "Id" in row
        assert "DeveloperName" in row
        assert "attributes" not in row


def test_list_flow_definitions(oauth_config):
    """``list_flow_definitions`` returns the expected field projection."""
    rows = salesforce_client.list_flow_definitions(oauth_config)
    assert isinstance(rows, list)
    for row in rows:
        # All projected fields should be present (values may be None).
        for field in ("Id", "DeveloperName", "ActiveVersionId", "LatestVersionId"):
            assert field in row


def test_list_flows(oauth_config):
    """``list_flows`` returns ``Flow`` version rows with the expected projection."""
    rows = salesforce_client.list_flows(oauth_config)
    assert isinstance(rows, list)
    for row in rows:
        for field in (
            "Id",
            "DefinitionId",
            "MasterLabel",
            "Status",
            "ProcessType",
            "VersionNumber",
        ):
            assert field in row


def test_list_flows_status_filter_returns_only_active(oauth_config):
    """When ``status='Active'`` is requested, every row has ``Status == 'Active'``."""
    rows = salesforce_client.list_flows(oauth_config, status="Active")
    for row in rows:
        assert row["Status"] == "Active"


def test_get_flow_round_trip(oauth_config):
    """If the org has any flows, ``get_flow`` returns the same row by Id.

    Skips cleanly when the org has no flows at all, since there's nothing to
    fetch. The other tests still exercise the listing endpoints in that case.
    """
    flows = salesforce_client.list_flows(oauth_config)
    if not flows:
        pytest.skip("Dev org has no flows to fetch.")

    flow_id = flows[0]["Id"]
    fetched = salesforce_client.get_flow(oauth_config, flow_id)
    assert fetched["Id"] == flow_id
    assert "MasterLabel" in fetched
    # By default Metadata is not requested.
    assert "Metadata" not in fetched


def test_get_flow_with_metadata_returns_node_graph(oauth_config):
    """``include_metadata=True`` returns the full flow definition JSON."""
    flows = salesforce_client.list_flows(oauth_config)
    if not flows:
        pytest.skip("Dev org has no flows to fetch.")

    flow_id = flows[0]["Id"]
    fetched = salesforce_client.get_flow(oauth_config, flow_id, include_metadata=True)
    assert fetched["Id"] == flow_id
    assert "Metadata" in fetched
    # The Metadata payload is a JSON object describing the flow body.
    assert isinstance(fetched["Metadata"], dict)
