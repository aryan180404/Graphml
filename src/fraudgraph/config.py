"""Decisions that are fixed before any result is seen.

Time steps are numbered 1 to 49, as in the Elliptic files.
"""

# The paper's split: train on steps 1 to 34, test on steps 35 to 49.
TRAIN_STEPS = (1, 34)
TEST_STEPS = (35, 49)

# Our tuning split lies wholly inside the paper's training period. Models are fitted on
# steps 1 to 29 and compared on steps 30 to 34. Test steps are never used for a choice.
FIT_STEPS = (1, 29)
VALIDATION_STEPS = (30, 34)

SEEDS = (0, 1, 2, 3, 4)

# Column layout of elliptic_txs_features.csv: transaction id, time step, then 165 features.
# The first 93 describe the transaction itself. The last 72 summarise its direct neighbours.
# (The paper counts the time step as a feature, which gives its totals of 94 and 166.)
N_FEATURES = 165
N_LOCAL_FEATURES = 93

# Elliptic's data page (Known issues, 9 December 2026) says that columns f23 to f94 and f131 to
# f166 were computed with information from after the transaction. f1 is the time step, so column
# f<k> sits at position k - 2 in our 165 features.
# Source: https://www.kaggle.com/datasets/ellipticco/elliptic-data-set
FUTURE_COLUMNS = (*range(23, 95), *range(131, 167))


def _positions(first: int, last: int) -> tuple[int, ...]:
    return tuple(range(first - 2, last - 1))


FEATURE_SETS = {
    # The paper's sets. Both contain flagged columns, so their scores are upper bounds.
    "LF": _positions(2, 94),    # local features only
    "AF": _positions(2, 166),   # all features
    # Sets without the flagged columns.
    "SAFE_LOCAL": _positions(2, 22),                        # the transaction itself
    "SAFE": _positions(2, 22) + _positions(95, 130),        # plus its parent transactions
}
TIME_SAFE_FEATURE_SETS = ("SAFE_LOCAL", "SAFE")

# Link direction for message passing. Row 0 of edge_index pays into row 1, so "forward" sends
# messages from the earlier transaction to the later one. "both" also sends them back in time.
EDGE_DIRECTIONS = ("forward", "both")


def feature_names(feature_set: str) -> list[str]:
    return [f"f{position + 2}" for position in FEATURE_SETS[feature_set]]


def is_time_safe(feature_set: str, use_edges: bool = False, edge_direction: str = "forward") -> bool:
    """True if a model uses no flagged column and no message from a later transaction."""
    return feature_set in TIME_SAFE_FEATURE_SETS and (not use_edges or edge_direction == "forward")


LICIT, ILLICIT, UNKNOWN = 0, 1, -1

# Assumed cost of one missed illicit transaction, in units of one false alarm. This is an
# assumption, not a figure from Elliptic or from any payment company. The report also shows
# how the threshold moves for the other ratios.
COST_MISSED_ILLICIT = 20.0
COST_FALSE_ALARM = 1.0
COST_RATIO_SENSITIVITY = (5.0, 10.0, 20.0, 50.0, 100.0)
