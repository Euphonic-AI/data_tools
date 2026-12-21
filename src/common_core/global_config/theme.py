"""Color themes for rendered charts and tables."""

# Color Palette
# https://coolors.co/2a4365-3182ce-278ea1-90e0ef-e2e8f0
COLORS = [
    "#2A4365",
    "#3182CE",
    "#278EA1",
    "#90E0EF",
    "#E2E8F0",
    "#F0F4F8",
    "#4A5568",
    "#6B7A8F",
    "#A0AEC0",
    "#C8D6EA",
    "#1A202C",
    "#4299E1",
    "#63B3ED",
    "#BEE3F8",
    "#D6DCE5",
]

BACKGROUND = "#FFFFFF"
TEXT = "#000000"

PRIMARY = COLORS[0]
SECONDARY = COLORS[1]
TERTIARY = COLORS[2]
QUATERNARY = COLORS[3]
QUINARY = COLORS[4]


FONT = "sans serif"


# Calculate color scale
# Takes an input integer and returns a color from the palette
def calculate_color_scale(value: int) -> str:
    """Calculate color scale."""
    assert isinstance(value, int)

    return COLORS[value % len(COLORS)]
