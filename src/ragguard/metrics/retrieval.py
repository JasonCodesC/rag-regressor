from ragguard.schemas.documents import RetrievedChunk


def recall_at_k(
    gold_doc_ids: list[str], gold_chunk_ids: list[str], retrieved: list[RetrievedChunk], k: int
) -> float | None:
    gold = set(gold_chunk_ids) if gold_chunk_ids else set(gold_doc_ids)
    if not gold:
        return None
    got = (
        {chunk.chunk_id for chunk in retrieved[:k]}
        if gold_chunk_ids
        else {chunk.doc_id for chunk in retrieved[:k]}
    )
    return len(gold & got) / len(gold)


def precision_at_k(
    gold_doc_ids: list[str], gold_chunk_ids: list[str], retrieved: list[RetrievedChunk], k: int
) -> float | None:
    gold = set(gold_chunk_ids) if gold_chunk_ids else set(gold_doc_ids)
    if not gold:
        return None
    got = (
        [chunk.chunk_id for chunk in retrieved[:k]]
        if gold_chunk_ids
        else [chunk.doc_id for chunk in retrieved[:k]]
    )
    if not got:
        return 0.0
    return sum(1 for item in got if item in gold) / k


def mrr(
    gold_doc_ids: list[str], gold_chunk_ids: list[str], retrieved: list[RetrievedChunk]
) -> float | None:
    gold = set(gold_chunk_ids) if gold_chunk_ids else set(gold_doc_ids)
    if not gold:
        return None
    for chunk in retrieved:
        key = chunk.chunk_id if gold_chunk_ids else chunk.doc_id
        if key in gold:
            return 1.0 / chunk.rank
    return 0.0
