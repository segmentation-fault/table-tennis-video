import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ttdemo.scoring import first_server_from, game_prob, match_prob, server_at  # noqa: E402

# Dominicy, Ley & Swan (2013), Table 1: P(A wins a set when A serves first)
TABLE1_M2_N11 = {  # (pa, pb): value
    (0.1, 0.2): 0.2300, (0.2, 0.5): 0.0568, (0.3, 0.7): 0.0219, (0.4, 0.4): 0.5000,
    (0.5, 0.6): 0.3121, (0.6, 0.5): 0.6878, (0.7, 0.3): 0.9780, (0.8, 0.9): 0.2300,
    (0.9, 0.1): 0.9999, (0.4, 0.3): 0.6964,
}
TABLE1_M5_N21 = {
    (0.1, 0.2): 0.1657, (0.3, 0.4): 0.2430, (0.5, 0.4): 0.7469, (0.6, 0.6): 0.5000,
    (0.7, 0.8): 0.2190, (0.4, 0.6): 0.0914,
}


@pytest.mark.parametrize("pq,val", TABLE1_M2_N11.items())
def test_matches_dominicy_table1_new_rules(pq, val):
    assert game_prob(0, 0, "A", *pq, m=2, n=11) == pytest.approx(val, abs=1.5e-4)


@pytest.mark.parametrize("pq,val", TABLE1_M5_N21.items())
def test_matches_dominicy_table1_old_rules(pq, val):
    assert game_prob(0, 0, "A", *pq, m=5, n=21) == pytest.approx(val, abs=1.5e-4)


def test_first_server_irrelevant_when_m_divides_n_minus_1():
    # Dominicy et al. Sec. 2.1: p^A_A = p^B_A
    for pa, pb in [(0.6, 0.5), (0.3, 0.7), (0.55, 0.45)]:
        assert game_prob(0, 0, "A", pa, pb) == pytest.approx(game_prob(0, 0, "B", pa, pb), abs=1e-12)


def test_serve_rotation():
    seq = "".join(server_at(t, "A") for t in range(24))
    assert seq == "AABBAABBAABBAABBAABB" + "ABAB"
    assert first_server_from(1, 0, "A") == "A" and first_server_from(2, 0, "A") == "B"


def test_live_scores_and_match():
    assert game_prob(10, 3, "A", 0.5, 0.5) > 0.99
    assert game_prob(3, 10, "A", 0.5, 0.5) < 0.01
    assert game_prob(10, 10, "A", 0.5, 0.5) == pytest.approx(0.5)
    assert match_prob(0, 0, 0.5, 0.5, G=3) == pytest.approx(0.5)
    assert match_prob(2, 0, 1.0, 0.5, G=3) == 1.0


from ttdemo.scoring import MatchChain, theta_from_prior  # noqa: E402
from ttdemo.odds import serve_win_probs  # noqa: E402


@pytest.mark.parametrize("pq,val", list(TABLE1_M2_N11.items())[:6])
def test_explicit_chain_single_game_matches_table1(pq, val):
    ch = MatchChain(*pq, first_server_match="A", games_to_win=1)
    assert ch.p_win(0, 0, 0, 0) == pytest.approx(val, abs=1.5e-4)


def test_explicit_chain_equals_recursion_everywhere():
    pa, pb = 0.57, 0.48
    ch = MatchChain(pa, pb, "A", games_to_win=3)
    g0 = game_prob(0, 0, "A", pa, pb)
    for (a, b) in [(0, 0), (3, 2), (7, 9), (10, 10), (11, 10), (12, 13)]:
        for ga, gb in [(0, 0), (1, 2), (2, 2)]:
            first_g = "A" if (ga + gb) % 2 == 0 else "B"
            live = game_prob(a, b, first_g, pa, pb)
            G = 3
            exp = match_prob(ga, gb, live, g0, G)
            assert ch.p_win(ga, gb, a, b) == pytest.approx(exp, abs=1e-9)


def test_prior_calibration_roundtrip():
    for prior in (0.3, 0.5, 0.65):
        th = theta_from_prior(prior, 3)
        pa, pb = serve_win_probs(th, -th)
        assert MatchChain(pa, pb, "A", 3).p_win(0, 0, 0, 0) == pytest.approx(prior, abs=1e-6)
        assert (th > 0) == (prior > 0.5) or prior == 0.5


DATA = Path(__file__).resolve().parents[1] / "data" / "openttgames"


@pytest.mark.skipif(not (DATA / "test_5" / "test_5.mp4").exists(), reason="needs OpenTTGames test_5 video")
def test_scoreboard_reader_held_out():
    from ttdemo.scoreboard import Templates, read_window
    T = Templates.load()
    v = str(DATA / "test_5" / "test_5.mp4")
    for f0, lab in [(680, (0, 0, 0, 0)), (2600, (1, 1, 0, 0)), (5960, (3, 1, 0, 0)), (8360, (4, 2, 0, 0))]:
        r, agree, _ = read_window(v, f0 - 60, f0 + 60, T)
        assert r == lab and agree >= 0.8
