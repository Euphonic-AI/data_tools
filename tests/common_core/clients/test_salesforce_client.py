"""Unit tests for the functional Salesforce client.

These tests fully mock ``simple_salesforce.Salesforce`` and ``get_oauth_token``
so they can run with no network and no Salesforce credentials. Integration
tests against the dev org live in ``test_salesforce_client_integration.py``
and auto-skip when the ``SALESFORCE_*`` (or ``ODBC_SALESFORCE_*``) env vars
are absent — there is no separate pytest flag.
"""

# standard library
from unittest.mock import MagicMock, patch

# third party
import pytest

# local
from common_core.clients import salesforce_client
from common_core.utils.oauth_utils import OAuthConfig


@pytest.fixture
def oauth_config() -> OAuthConfig:
    # Built via **kwargs to match the convention in database_integrations.py
    # and avoid mypy demanding every Optional field be named.
    kwargs: dict = {
        "grant_type": "password",
        "username": "user@example.com",
        "password": "pw+token",
        "client_id": "ck",
        "client_secret": "cs",
        "token_url": "https://login.salesforce.com/services/oauth2/token",
    }
    return OAuthConfig(**kwargs)


@pytest.fixture
def fake_token() -> dict:
    return {
        "access_token": "ACCESS",
        "instance_url": "https://test.my.salesforce.com",
        "token_type": "Bearer",
        "expires_in": 7200,
    }


@pytest.fixture
def patched_session(fake_token):
    """Patch get_oauth_token + Salesforce. Yields the mock Salesforce instance."""
    with (
        patch.object(
            salesforce_client, "get_oauth_token", return_value=fake_token
        ) as mock_get_token,
        patch.object(salesforce_client, "Salesforce") as mock_sf_cls,
    ):
        mock_sf = MagicMock(name="Salesforce")
        mock_sf_cls.return_value = mock_sf
        yield {"sf": mock_sf, "sf_cls": mock_sf_cls, "get_token": mock_get_token}


# --- build_salesforce_oauth_config ---------------------------------------


def test_build_oauth_config_appends_security_token():
    cfg = salesforce_client.build_salesforce_oauth_config(
        consumer_key="CK",
        consumer_secret="CS",
        username="u@example.com",
        password="pw",
        security_token="TOKEN",
        login_url="https://login.salesforce.com",
    )
    assert cfg.password == "pwTOKEN"
    # consumer_key/secret get mapped to client_id/client_secret by model_post_init
    assert cfg.client_id == "CK"
    assert cfg.client_secret == "CS"
    # token_url is derived from login_url
    assert cfg.token_url == "https://login.salesforce.com/services/oauth2/token"


def test_build_oauth_config_no_security_token_leaves_password_intact():
    cfg = salesforce_client.build_salesforce_oauth_config(
        consumer_key="CK",
        consumer_secret="CS",
        username="u@example.com",
        password="pw",
    )
    assert cfg.password == "pw"


def test_build_oauth_config_password_grant_requires_username_password():
    with pytest.raises(ValueError, match="username and password"):
        salesforce_client.build_salesforce_oauth_config(
            consumer_key="CK", consumer_secret="CS", username="u", password=None
        )


def test_build_oauth_config_client_credentials_grant():
    cfg = salesforce_client.build_salesforce_oauth_config(
        consumer_key="CK",
        consumer_secret="CS",
        grant_type="client_credentials",
    )
    assert cfg.grant_type == "client_credentials"
    assert cfg.username is None
    assert cfg.password is None


# --- make_session --------------------------------------------------------


def test_make_session_wires_token_and_instance_url(oauth_config, patched_session):
    sess = salesforce_client.make_session(oauth_config)
    assert sess is patched_session["sf"]
    patched_session["sf_cls"].assert_called_once_with(
        instance_url="https://test.my.salesforce.com",
        session_id="ACCESS",
        version="60.0",
    )


def test_make_session_raises_on_missing_instance_url(oauth_config):
    bad_token = {"access_token": "ACCESS"}  # no instance_url
    with patch.object(salesforce_client, "get_oauth_token", return_value=bad_token):
        with pytest.raises(ValueError, match="instance_url"):
            salesforce_client.make_session(oauth_config)


def test_make_session_respects_api_version_override(oauth_config, patched_session):
    salesforce_client.make_session(oauth_config, api_version="59.0")
    patched_session["sf_cls"].assert_called_once_with(
        instance_url="https://test.my.salesforce.com",
        session_id="ACCESS",
        version="59.0",
    )


# --- query / tooling_query -----------------------------------------------


def test_query_returns_records_with_attributes_stripped(oauth_config, patched_session):
    patched_session["sf"].query_all.return_value = {
        "totalSize": 2,
        "done": True,
        "records": [
            {"attributes": {"type": "Contact", "url": "/x"}, "Id": "001", "Name": "A"},
            {"attributes": {"type": "Contact", "url": "/x"}, "Id": "002", "Name": "B"},
        ],
    }
    out = salesforce_client.query(oauth_config, "SELECT Id, Name FROM Contact")
    assert out == [{"Id": "001", "Name": "A"}, {"Id": "002", "Name": "B"}]
    patched_session["sf"].query_all.assert_called_once_with(
        "SELECT Id, Name FROM Contact", include_deleted=False
    )


def test_tooling_query_single_page(oauth_config, patched_session):
    patched_session["sf"].toolingexecute.return_value = {
        "done": True,
        "records": [
            {
                "attributes": {"type": "FlowDefinition"},
                "Id": "300",
                "DeveloperName": "F1",
            },
        ],
    }
    out = salesforce_client.tooling_query(
        oauth_config, "SELECT Id, DeveloperName FROM FlowDefinition"
    )
    assert out == [{"Id": "300", "DeveloperName": "F1"}]
    # SOQL must be URL-encoded into the action path.
    (action,), kwargs = patched_session["sf"].toolingexecute.call_args
    assert action.startswith("query/?q=")
    assert "FlowDefinition" in action  # ensures the SOQL made it through
    assert kwargs == {"method": "GET"}


def test_tooling_query_paginates_via_next_records_url(oauth_config, patched_session):
    page1 = {
        "done": False,
        "nextRecordsUrl": "/services/data/v60.0/tooling/query/01gAAA-2000",
        "records": [
            {"attributes": {"type": "Flow"}, "Id": "301", "MasterLabel": "F1"},
        ],
    }
    page2 = {
        "done": True,
        "records": [
            {"attributes": {"type": "Flow"}, "Id": "302", "MasterLabel": "F2"},
        ],
    }
    patched_session["sf"].toolingexecute.side_effect = [page1, page2]

    out = salesforce_client.tooling_query(oauth_config, "SELECT Id FROM Flow")
    assert [r["Id"] for r in out] == ["301", "302"]

    # Second call should use the path relative to /tooling/.
    second_action = patched_session["sf"].toolingexecute.call_args_list[1].args[0]
    assert second_action == "query/01gAAA-2000"


def test_tooling_query_raises_on_malformed_next_url(oauth_config, patched_session):
    patched_session["sf"].toolingexecute.return_value = {
        "done": False,
        "nextRecordsUrl": "/some/other/path",
        "records": [],
    }
    with pytest.raises(ValueError, match="nextRecordsUrl"):
        salesforce_client.tooling_query(oauth_config, "SELECT Id FROM Flow")


# --- get_sobject / get_tooling_sobject -----------------------------------


def test_get_sobject_passes_field_projection(oauth_config, patched_session):
    patched_session["sf"].restful.return_value = {
        "attributes": {"type": "Contact"},
        "Id": "001",
        "Email": "a@b.com",
    }
    out = salesforce_client.get_sobject(
        oauth_config, "Contact", "001", fields=["Id", "Email"]
    )
    assert out == {"Id": "001", "Email": "a@b.com"}
    patched_session["sf"].restful.assert_called_once_with(
        "sobjects/Contact/001", params={"fields": "Id,Email"}, method="GET"
    )


def test_get_sobject_without_fields_omits_param(oauth_config, patched_session):
    patched_session["sf"].restful.return_value = {"Id": "001"}
    salesforce_client.get_sobject(oauth_config, "Contact", "001")
    patched_session["sf"].restful.assert_called_once_with(
        "sobjects/Contact/001", params=None, method="GET"
    )


def test_get_tooling_sobject_with_fields(oauth_config, patched_session):
    patched_session["sf"].toolingexecute.return_value = {
        "attributes": {"type": "Flow"},
        "Id": "301",
        "Metadata": {"start": {}, "decisions": []},
    }
    out = salesforce_client.get_tooling_sobject(
        oauth_config, "Flow", "301", fields=["Metadata"]
    )
    assert out == {"Id": "301", "Metadata": {"start": {}, "decisions": []}}
    patched_session["sf"].toolingexecute.assert_called_once_with(
        "sobjects/Flow/301?fields=Metadata", method="GET"
    )


# --- flow conveniences ---------------------------------------------------


def test_list_flow_definitions_builds_soql_and_strips_attrs(
    oauth_config, patched_session
):
    patched_session["sf"].toolingexecute.return_value = {
        "done": True,
        "records": [
            {
                "attributes": {"type": "FlowDefinition"},
                "Id": "300",
                "DeveloperName": "F1",
                "NamespacePrefix": None,
                "ActiveVersionId": "301",
                "LatestVersionId": "302",
            }
        ],
    }
    out = salesforce_client.list_flow_definitions(oauth_config)
    assert len(out) == 1
    assert out[0]["DeveloperName"] == "F1"
    assert "attributes" not in out[0]
    action = patched_session["sf"].toolingexecute.call_args.args[0]
    assert "FlowDefinition" in action
    assert "WHERE" not in action  # no namespace filter


def test_list_flow_definitions_filters_by_namespace(oauth_config, patched_session):
    patched_session["sf"].toolingexecute.return_value = {"done": True, "records": []}
    salesforce_client.list_flow_definitions(oauth_config, namespace="acme")
    action = patched_session["sf"].toolingexecute.call_args.args[0]
    # The namespace literal should be embedded as a quoted SOQL string.
    assert "NamespacePrefix" in action
    assert "acme" in action


def test_list_flow_definitions_escapes_soql_injection(oauth_config, patched_session):
    """A namespace value containing a single quote must be escaped, not injected."""
    patched_session["sf"].toolingexecute.return_value = {"done": True, "records": []}
    salesforce_client.list_flow_definitions(oauth_config, namespace="acme' OR Name='x")
    action = patched_session["sf"].toolingexecute.call_args.args[0]
    # The raw, unescaped injection must not survive URL-encoding.
    # %27 is "'", and the escape adds a backslash before each "'".
    # We assert the escaped backslash sequence appears.
    assert "%5C%27" in action or "\\%27" in action


def test_escape_soql_literal_full_grammar():
    """Every SOQL string-literal special char is escaped, in safe order.

    Backslash must be doubled first so subsequent replacements don't
    accidentally escape the escape character.
    """
    assert salesforce_client._escape_soql_literal("\\") == "\\\\"
    assert salesforce_client._escape_soql_literal("'") == "\\'"
    assert salesforce_client._escape_soql_literal('"') == '\\"'
    assert salesforce_client._escape_soql_literal("\n") == "\\n"
    assert salesforce_client._escape_soql_literal("\r") == "\\r"
    assert salesforce_client._escape_soql_literal("\t") == "\\t"
    assert salesforce_client._escape_soql_literal("\b") == "\\b"
    assert salesforce_client._escape_soql_literal("\f") == "\\f"
    # Combined: each special is escaped exactly once. Backslash-first
    # ordering means the embedded \n is escaped only once (the input
    # newline becomes "\\n", not "\\\\n").
    assert salesforce_client._escape_soql_literal("a'b\\c\nd") == "a\\'b\\\\c\\nd"


def test_list_flows_no_filters(oauth_config, patched_session):
    patched_session["sf"].toolingexecute.return_value = {"done": True, "records": []}
    salesforce_client.list_flows(oauth_config)
    action = patched_session["sf"].toolingexecute.call_args.args[0]
    assert "FROM+Flow" in action or "FROM%20Flow" in action
    assert "WHERE" not in action


def test_list_flows_with_status_and_process_type(oauth_config, patched_session):
    patched_session["sf"].toolingexecute.return_value = {"done": True, "records": []}
    salesforce_client.list_flows(
        oauth_config, status="Active", process_type="AutoLaunchedFlow"
    )
    action = patched_session["sf"].toolingexecute.call_args.args[0]
    assert "Status" in action
    assert "Active" in action
    assert "AutoLaunchedFlow" in action
    assert "AND" in action  # both clauses present


def test_get_flow_without_metadata(oauth_config, patched_session):
    patched_session["sf"].toolingexecute.return_value = {
        "Id": "301",
        "MasterLabel": "F1",
    }
    salesforce_client.get_flow(oauth_config, "301")
    action = patched_session["sf"].toolingexecute.call_args.args[0]
    assert "sobjects/Flow/301?fields=" in action
    assert "Metadata" not in action


def test_get_flow_with_metadata(oauth_config, patched_session):
    patched_session["sf"].toolingexecute.return_value = {
        "Id": "301",
        "Metadata": {"start": {}},
    }
    salesforce_client.get_flow(oauth_config, "301", include_metadata=True)
    action = patched_session["sf"].toolingexecute.call_args.args[0]
    assert "Metadata" in action


# --- cache reuse contract ------------------------------------------------


def test_repeated_calls_reuse_oauth_token_cache(oauth_config, patched_session):
    """Each public call delegates to get_oauth_token, which is itself disk-cached.

    The unit-test contract: every entry point invokes get_oauth_token exactly
    once per call. Caching behavior beyond that is the responsibility of
    get_oauth_token (covered by oauth_utils tests).
    """
    patched_session["sf"].query_all.return_value = {"records": []}
    patched_session["sf"].toolingexecute.return_value = {"done": True, "records": []}

    salesforce_client.query(oauth_config, "SELECT Id FROM Contact")
    salesforce_client.tooling_query(oauth_config, "SELECT Id FROM FlowDefinition")
    salesforce_client.list_flow_definitions(oauth_config)

    assert patched_session["get_token"].call_count == 3
