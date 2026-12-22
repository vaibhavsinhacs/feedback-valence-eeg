"""Ordered execution of independent participant or session tasks."""


def ordered_map(function, tasks, workers: int) -> list:
    """Apply a function to each task, preserving input order across worker counts."""
    if workers <= 1:
        return list(map(function, tasks))
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(function, tasks, chunksize=1))
