"""Self-check for the CROW severity parser — the one non-trivial bit of the join."""

from roadwear.clients.gemeente_utrecht import severity_to_score


def test_severity_to_score():
    assert severity_to_score("G") == 0.0
    # ernst (L/M/E) is ignored; the omvang digit is the score, as on the province scale
    assert [severity_to_score(c) for c in ("L1", "M1", "E1")] == [1.0, 1.0, 1.0]
    assert [severity_to_score(c) for c in ("L2", "M2", "E2")] == [2.0, 2.0, 2.0]
    assert [severity_to_score(c) for c in ("L3", "M3", "E3")] == [3.0, 3.0, 3.0]
    for bad in (None, float("nan"), "", "nvt", "L"):
        assert severity_to_score(bad) != severity_to_score(bad) or bad == ""


if __name__ == "__main__":
    test_severity_to_score()
    print("ok")
