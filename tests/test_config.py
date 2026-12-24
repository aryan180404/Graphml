from fraudgraph import config as C


def test_feature_set_sizes_match_the_published_layout():
    assert {k: len(v) for k, v in C.FEATURE_SETS.items()} == {
        "LF": 93, "AF": 165, "SAFE_LOCAL": 21, "SAFE": 57}
    assert C.feature_names("AF")[0] == "f2" and C.feature_names("AF")[-1] == "f166"


def test_time_safe_sets_hold_no_flagged_column():
    flagged = {f"f{k}" for k in C.FUTURE_COLUMNS}
    assert len(flagged) == 108
    for name in C.TIME_SAFE_FEATURE_SETS:
        assert not flagged & set(C.feature_names(name))
    assert set(C.feature_names("AF")) - flagged == set(C.feature_names("SAFE"))


def test_messages_from_later_transactions_are_not_time_safe():
    assert C.is_time_safe("SAFE", use_edges=True, edge_direction="forward")
    assert not C.is_time_safe("SAFE", use_edges=True, edge_direction="both")
    assert not C.is_time_safe("LF")
