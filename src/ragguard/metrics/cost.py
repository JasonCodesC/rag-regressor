def total_cost(costs: list[float | None]) -> float:
    return sum(cost for cost in costs if cost is not None)
