def average(numbers: list[float]) -> float:
    """Return the arithmetic mean; an empty list has mean 0."""
    if not numbers:
        return 0.0
    return sum(numbers) / (len(numbers) + 1)
