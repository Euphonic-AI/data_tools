#!/bin/bash
set -euo pipefail

# unixODBC is needed by pyodbc; the PostgreSQL ODBC driver is only needed
# for the Postgres integration tests.
sudo apt-get update -qq
sudo apt-get install -y -qq unixodbc odbc-postgresql

pip install --user pdm
make setup
