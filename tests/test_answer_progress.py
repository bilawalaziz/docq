import re

from frontend.answer_progress import SEGMENTS, caption, stage, track

ESTIMATE = {"path": "generate", "measured_ms": 400.0, "seconds": {"low": 3.0, "expected": 4.0, "high": 6.0}}


class TestStage:
    def test_walks_through_the_pipeline(self):
        assert stage(0.05, ESTIMATE) == "Checking your question"
        assert stage(0.3, ESTIMATE) == "Flipping through pages"
        assert stage(0.5, ESTIMATE) == "Reading the best passages"
        assert stage(3.0, ESTIMATE) == "Writing the answer"

    def test_says_when_it_runs_over(self):
        assert stage(5.0, ESTIMATE).startswith("Taking longer")

    def test_a_cache_hit_has_its_own_label(self):
        hit = {"path": "cache_hit", "measured_ms": 20.0, "seconds": {"low": 0.02, "expected": 0.02, "high": 0.02}}
        assert stage(0.01, hit) == "Found a matching answer on the shelf"

    def test_without_an_estimate(self):
        assert stage(1.0, None) == "Reading your documents"


class TestCaption:
    def test_shows_elapsed_against_the_estimate(self):
        assert caption(2.0, ESTIMATE).endswith("2.0 s of about 4.0 s")

    def test_without_an_estimate_only_elapsed(self):
        assert caption(1.5, None).endswith("· 1.5 s")


class TestTrack:
    def test_crawls_for_exactly_the_estimated_time(self):
        out = track(ESTIMATE)
        assert "dq-crawl 4.00s linear forwards" in out
        assert "dq-grow 4.00s linear forwards" in out

    def test_without_an_estimate_the_worm_wanders_and_leaves_no_trail(self):
        out = track(None)
        assert "dq-wander" in out
        assert 'class="dq-trail"' not in out

    def test_has_one_head(self):
        out = track(ESTIMATE)
        assert len(re.findall(r'class="dq-seg', out)) == SEGMENTS
        assert out.count("dq-head\"") == 1
