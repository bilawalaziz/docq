"""A worm crawling toward the answer, paced by the API's estimate; the API reports no progress itself."""

SEGMENTS = 7
# Without an estimate the worm paces back and forth over this many seconds.
WANDER_SECONDS = 6

# The crawl stops at 95% of the track, short of the book until the answer arrives.
STYLE = """
<style>
.dq-track{position:relative;height:40px;margin:10px 0 0}
.dq-ground,.dq-trail{position:absolute;left:0;bottom:4px;height:6px;border-radius:3px}
.dq-ground{right:0;background:rgba(128,128,128,.18)}
.dq-trail{width:0;background:linear-gradient(90deg,rgba(76,175,80,.1),#4caf50)}
.dq-goal{position:absolute;right:0;bottom:0;font-size:22px;line-height:1}
.dq-worm{position:absolute;left:0;bottom:9px;display:flex;align-items:flex-end}
.dq-seg{width:11px;height:11px;margin-left:-3px;border-radius:50%;background:#6cc56c;
  box-shadow:inset -2px -2px 0 rgba(0,0,0,.12);animation:dq-bob .9s ease-in-out infinite}
.dq-head{position:relative;width:15px;height:15px;background:#4caf50}
.dq-head::after{content:"";position:absolute;top:4px;right:3px;width:3px;height:3px;
  border-radius:50%;background:#1b1b1b}
@keyframes dq-bob{0%,100%{transform:translateY(0)}50%{transform:translateY(-6px)}}
@keyframes dq-crawl{to{left:calc(95% - 70px)}}
@keyframes dq-grow{to{width:calc(95% - 20px)}}
@keyframes dq-wander{to{left:calc(100% - 100px)}}
@media (prefers-reduced-motion:reduce){.dq-seg{animation:none}}
</style>
"""


def expected_seconds(estimate: dict | None) -> float | None:
    return ((estimate or {}).get("seconds") or {}).get("expected")


def stage(elapsed: float, estimate: dict | None) -> str:
    expected = expected_seconds(estimate)
    if not expected:
        return "Reading your documents"
    if estimate["path"] == "cache_hit":
        return "Found a matching answer on the shelf"
    pre = estimate["measured_ms"] / 1000
    if elapsed > expected:
        return "Taking longer than estimated, still writing"
    if elapsed < pre * 0.3:
        return "Checking your question"
    if elapsed < pre:
        return "Flipping through pages"
    if elapsed < pre + (expected - pre) * 0.15:
        return "Reading the best passages"
    return "Writing the answer"


def caption(elapsed: float, estimate: dict | None) -> str:
    expected = expected_seconds(estimate)
    timing = f"{elapsed:.1f} s" + (f" of about {expected:.1f} s" if expected else "")
    return f"{stage(elapsed, estimate)} · {timing}"


def track(estimate: dict | None) -> str:
    """Drawn once per answer; the browser animates it, so the motion stays smooth."""
    expected = expected_seconds(estimate)
    if expected:
        # Linear, so the worm's position is the share of the estimated time gone.
        duration = expected
        worm = f"animation:dq-crawl {duration:.2f}s linear forwards"
        trail = (
            f'<div class="dq-trail" style="animation:dq-grow {duration:.2f}s linear forwards">'
            "</div>"
        )
    else:
        worm = f"animation:dq-wander {WANDER_SECONDS}s ease-in-out infinite alternate"
        trail = ""
    segments = "".join(
        # Later delays toward the head, so the wave runs from tail to head.
        f'<span class="dq-seg{" dq-head" if i == SEGMENTS - 1 else ""}" '
        f'style="animation-delay:{(i - SEGMENTS) * 0.12:.2f}s"></span>'
        for i in range(SEGMENTS)
    )
    return (
        f'{STYLE}<div class="dq-track"><div class="dq-ground"></div>{trail}'
        '<span class="dq-goal">📖</span>'
        f'<div class="dq-worm" style="{worm}">{segments}</div></div>'
    )
