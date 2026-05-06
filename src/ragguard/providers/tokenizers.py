import math


def approx_token_count(text: str) -> int:
    return int(math.ceil(len(text.split()) * 1.3))
