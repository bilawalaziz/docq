# After this long in the queue a stopped worker is the likelier cause than a busy one.
QUEUE_WARNING_SECONDS = 30


def _duration(seconds: int) -> str:
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes}m {secs:02d}s" if minutes else f"{secs}s"


def describe(status: dict, waited_seconds: float) -> tuple[int, str]:
    """Bar position (0-100) and label for a document still in flight."""
    progress = status.get("progress")
    if progress:
        text = (
            f"{progress['label']} {progress['done']}/{progress['total']}"
            f" · {progress['percent']}%"
        )
        if progress.get("eta_seconds") is not None:
            text += f" · about {_duration(progress['eta_seconds'])} left"
        return progress["percent"], text

    if status.get("status") == "processing":
        return 0, "Starting…"
    if waited_seconds >= QUEUE_WARNING_SECONDS:
        return 0, (
            f"Still queued after {_duration(waited_seconds)}. "
            "Check that the worker is running."
        )
    return 0, "Queued, waiting for a worker…"
