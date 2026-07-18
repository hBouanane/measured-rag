"""Deterministic retrieval metrics over binary document-level relevance."""


def recall_at_k(relevant: set[str], retrieved: list[str], k: int) -> float:
    # TODO(you): fraction of relevant ids found in the first k distinct retrieved ids; 0.0 when
    # relevant is empty — see LEARNING_PATH.md
    raise NotImplementedError


def mrr(relevant: set[str], retrieved: list[str]) -> float:
    # TODO(you): 1/rank of the first relevant hit over distinct retrieved ids (1-based); 0.0 if none
    # hit — see LEARNING_PATH.md
    raise NotImplementedError


def ndcg_at_k(relevant: set[str], retrieved: list[str], k: int) -> float:
    # TODO(you): DCG uses gain 1/log2(position+1) at each relevant position in the deduplicated
    # top-k; divide by the ideal DCG of min(len(relevant), k) hits at the top — see LEARNING_PATH.md
    raise NotImplementedError
