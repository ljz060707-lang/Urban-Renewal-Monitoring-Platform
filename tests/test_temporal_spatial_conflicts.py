from shapely.geometry import box, mapping
from urban_monitor.submeter.application_temporal import split_merge_conflicts


def row(uid, g):
    return {'observation_id': uid, 'geometry': mapping(g)}


def test_split_merge_matches_exhaustive_rule():
    before = [row('a', box(0, 0, 10, 10)), row('b', box(20, 0, 23, 3)), row('c', box(23, 0, 26, 3))]
    after = [row('d', box(0, 0, 5, 10)), row('e', box(5, 0, 10, 10)), row('f', box(20, 0, 26, 3))]
    assert split_merge_conflicts(before, after) == {'a', 'b', 'c', 'd', 'e', 'f'}


def test_tiny_stable_and_boundary_contact_are_not_split():
    before = [row('a', box(0, 0, .1, .1)), row('b', box(.1, 0, .2, .1))]
    after = [row('c', box(0, 0, .1, .1)), row('d', box(.1, 0, .2, .1))]
    assert split_merge_conflicts(before, after) == set()
    assert split_merge_conflicts(before, []) == set()
