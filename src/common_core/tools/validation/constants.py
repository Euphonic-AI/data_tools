"""Validation constants and configuration."""

# --- Config structure keys ---
CONFIG_KEY_ENV = "env"
CONFIG_KEY_PARAMETERS = "parameters"
CONFIG_KEY_INPUT_SOURCES = "input_sources"
CONFIG_KEY_NAME = "name"
CONFIG_KEY_VALUE = "value"

# Env params to ignore during validation
IGNORED_ENV_PARAMS = frozenset({"NODE_NAME", "EXPECTED_CONNECTIONS"})

# Formula parameter names
PARAM_DATAFRAME_FORMULA = "dataframe_formula"
PARAM_DATAFRAME_FORMULA_LIST = "dataframe_formula_list"

# Formula parameters that need validation
FORMULA_PARAMETERS = frozenset(
    {
        PARAM_DATAFRAME_FORMULA,
        PARAM_DATAFRAME_FORMULA_LIST,  # Contains nested formulas
    }
)

# Disallowed patterns in formulas (security)
# Each tuple is (regex_pattern, human_readable_description)
DISALLOWED_FORMULA_PATTERNS = (
    (r"\bimport\b", "import statements"),
    # Match dunder attribute access like .__class__ or .__dict__
    # Also match dunder functions like __import__
    # but not column names like ia_crm__Status__c (no dot before, doesn't end with __)
    (r"\.__\w+__\b", "dunder attributes"),
    (r"\b__\w+__\s*\(", "dunder functions"),
    (r"\bexec\b", "exec()"),
    (r"\beval\b", "eval()"),
    (r"\bcompile\b", "compile()"),
    (r"\bopen\b", "open()"),
    (r"\bos\.", "os module"),
    (r"\bsys\.", "sys module"),
    (r"\bsubprocess\b", "subprocess module"),
    (r"\bglobals\b", "globals()"),
    (r"\blocals\b", "locals()"),
    (r"\bgetattr\b", "getattr()"),
    (r"\bsetattr\b", "setattr()"),
    (r"\bdelattr\b", "delattr()"),
)

# Template variable pattern (skip formula validation if present)
TEMPLATE_VAR_PATTERN = r"\{\{.*?\}\}"
