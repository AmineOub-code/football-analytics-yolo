import numpy as np
import pytest

from football_analytics.possession import PossessionTracker

PLAYERS = np.array([[100, 100], [300, 100], [500, 100]], dtype=np.float32)
TEAMS = np.array([0, 1, 0])
IDS = np.array([7, 8, 9])


def test_closest_player_holds_ball():
    pt = PossessionTracker(max_distance_px=70)
    assert pt.update(np.array([290, 110]), PLAYERS, TEAMS, IDS) == 8
    assert pt.current_team == 1


def test_no_holder_beyond_max_distance():
    pt = PossessionTracker(max_distance_px=50)
    assert pt.update(np.array([200, 100]), PLAYERS, TEAMS, IDS) is None
    assert pt.current_team is None
    assert pt.team_possession == {}


def test_last_team_kept_when_ball_free():
    pt = PossessionTracker()
    pt.update(np.array([100, 100]), PLAYERS, TEAMS, IDS)
    assert pt.update(None, PLAYERS, TEAMS, IDS) is None
    assert pt.update(np.array([1000, 1000]), PLAYERS, TEAMS, IDS) is None
    assert pt.current_team == 0
    assert pt.team_possession == {0: pytest.approx(100.0)}


def test_percentages_sum_to_100():
    pt = PossessionTracker()
    for _ in range(3):
        pt.update(np.array([100, 100]), PLAYERS, TEAMS, IDS)
    pt.update(np.array([300, 100]), PLAYERS, TEAMS, IDS)
    poss = pt.team_possession
    assert sum(poss.values()) == pytest.approx(100.0)
    assert poss[0] == pytest.approx(75.0)
    assert poss[1] == pytest.approx(25.0)


def test_no_players():
    pt = PossessionTracker()
    empty = np.empty((0, 2), dtype=np.float32)
    assert pt.update(np.array([1, 1]), empty, np.array([]), np.array([])) is None
    assert pt.team_possession == {}


def test_referee_does_not_take_possession():
    pt = PossessionTracker()
    pt.update(np.array([100, 100]), PLAYERS, TEAMS, IDS)
    teams = np.array([0, -1, 0])
    assert pt.update(np.array([300, 100]), PLAYERS, teams, IDS) == 8
    assert pt.current_team == 0
