# ADR-0005: Dependency Versioning Strategy

**Status:** Accepted
**Date:** 2026-02-04
**Deciders:** Engineering Team

## Context

As a library package consumed by other services, our dependency version constraints directly impact downstream consumers. We experienced breaking changes when pandas 3.0.0 was released, requiring code changes across multiple test files and tool implementations due to:

- String dtype changes (object → StringDtype)
- Datetime range expansion (datetime64[ns] → datetime64[us])
- Empty DataFrame concat behavior changes

Our previous approach of using only lower bounds (`>=`) allowed unrestricted major version upgrades, exposing consumers to breaking changes.

## Decision

We will use **PEP 440 version specifiers** to balance stability and flexibility:

### Major Version Lock for Most Dependencies (Allows Minor + Patch)

- **Format**: `>=X.Y.Z,<(X+1).0` (locks major version)
- **Examples**:
  - `>=2.2.3,<3.0` allows 2.2.3, 2.3.0, 2.9.99 but blocks 3.0.0
  - `>=1.54.0,<2.0` allows 1.54.0→1.99.99 but blocks 2.0.0
- **Use for**: Stable libraries following semantic versioning (36 main dependencies)
- **Dependencies**: pandas, pydantic, sqlalchemy, torch, scikit-learn, polars, etc.

### Tilde `~` for Critical Dependencies (Allows Patch Only)

- **Format**: `~=X.Y.Z` equivalent to `>=X.Y.Z,<X.(Y+1).0`
- **Examples**:
  - `~=3.0.4` allows 3.0.4→3.0.99 but blocks 3.1.0
  - `~=2.32.3` allows 2.32.3→2.32.99 but blocks 2.33.0
- **Use for**: Database drivers, type stubs, packages with documented breaking changes (7 dependencies)
- **Dependencies**:
  - `xgboost~=3.0.4` - Breaking serialization change in 3.1.x (incompatible with SHAP)
  - `requests~=2.32.3` - Critical HTTP client used in 6+ source files
  - `psycopg2-binary~=2.9.10` - PostgreSQL driver; connection API changes break integrations
  - `pyodbc~=5.2.0` - ODBC driver; heavily mocked in tests; API critical
  - `types-requests~=2.32.0.20240914` - Type stub must match runtime version
  - `types-python-dateutil~=2.9.0.20250516` - Type stub for dateutil
  - `types-PyYAML~=6.0.12.20240917` - Type stub for PyYAML

### Exact `==` for Formatters (No Updates)

- **Format**: `==X.Y.Z` exact version only
- **Example**: `==24.10.0` for black
- **Use for**: Code formatters requiring team consistency (1 dependency)
- **Dependencies**: `black==24.10.0`

## Rationale

### Benefits

1. **Prevents breaking changes** - Major version upgrades require deliberate action
2. **Security patches allowed** - Minor/patch versions can auto-update
3. **Consumer stability** - Downstream services get predictable dependency ranges
4. **Clear intent** - Operators explicitly communicate upgrade policy

### Trade-offs

- **Manual major upgrades** - Requires deliberate branch + testing for major versions
- **Delayed features** - Can't auto-adopt new major version features
- **Potential conflicts** - Stricter constraints may conflict with consumer requirements

### Why Not Commit pdm.lock?

We decided **not to commit pdm.lock** because:
- This is a library, not an application - consumers resolve dependencies themselves
- Developers may use different platforms (macOS, Linux) with different lock files
- CI/CD resolves fresh from pyproject.toml constraints
- Lock file can be regenerated locally with `pdm lock --update-reuse`

This decision can be revisited if reproducibility issues arise.

## Consequences

### Positive

- No more surprise breaking changes like pandas 3.0.0
- Clear upgrade path for major versions (feature branch → test → merge)
- Dependencies grouped by operator type in pyproject.toml for easy scanning

### Negative

- Must manually update upper bounds to adopt new major versions
- More restrictive than `>=` - may require coordination with consumers

### Neutral

- `pdm.lock` remains in .gitignore (not committed to repo)
- Developers can regenerate lock file locally with `pdm lock --update-reuse` as needed

## Implementation

All 51 dependencies have been categorized:
- **36** use caret `^` (most utilities and stable libraries)
- **7** use tilde `~` (critical dependencies with known breaking changes)
- **1** uses exact `==` (black formatter)
- **6** added version constraints to previously unspecified deps

Dependencies are grouped by operator type in pyproject.toml with comment headers for easy scanning.

## Upgrade Process for Major Versions

When a new major version of a dependency is released:

1. Create feature branch: `feature/upgrade-<package>-<version>`
2. Update constraint in `pyproject.toml` (e.g., `^2.2.3` → `^3.0.0`)
3. Regenerate lock: `pdm lock --update-reuse`
4. Run full test suite: `pdm run pytest`
5. Fix breaking changes with version-specific handling if needed
6. Document changes in commit message
7. Create PR and merge after CI passes

## Evidence from Codebase

**Tight couplings justifying tilde `~`:**
- **requests**: 6 source files import; critical HTTP retry/connection pool logic
- **xgboost**: Git commit 84451d8 documents breaking serialization in 3.1.x
- **psycopg2-binary/pyodbc**: Database drivers with connection API changes
- **Type stubs**: Must match runtime library versions for type checking

**Stable APIs allowing caret `^`:**
- **pandas**: 26+ tool files; version-specific code exists but stable within 2.x
- **pydantic**: 9 files import; v2.x API stable with @validator decorators
- **sqlalchemy**: v2.x core API stable; no v3 planned soon
- **Most utilities**: Follow semantic versioning conventions

**Breaking changes in git history:**
- XGBoost 3.1.0: Serialization format incompatible with SHAP (commit 84451d8)
- Google SDK migration: google-generativeai → google-genai (commit 6ba5702)
- Pandas 3.0: datetime64[ns] → datetime64[us] range expansion (version checks in tests)

## References

- [Python Packaging Guide - Version Specifiers](https://packaging.python.org/en/latest/specifications/version-specifiers/)
- [PDM Documentation - Dependency Specification](https://pdm-project.org/latest/usage/dependency/)
- [Semantic Versioning 2.0.0](https://semver.org/)
- Commit `6a20666`: pandas 3.0.0 compatibility fixes
- Commit `84451d8`: XGBoost 3.1.x breaking change documentation
- Related ADRs: ADR-0001 (Type Preservation), ADR-0002 (Metadata Propagation)
