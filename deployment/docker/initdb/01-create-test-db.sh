#!/bin/bash
# Runs once on first initialization of the postgres volume.
# Creates a dedicated test database so integration tests never touch
# the development database.
set -euo pipefail

echo "Creating test database ${POSTGRES_TEST_DB} for test isolation..."
psql -v ON_ERROR_STOP=1 -U "${POSTGRES_USER}" -d "${POSTGRES_DB}" <<-EOSQL
    CREATE DATABASE ${POSTGRES_TEST_DB};
EOSQL
