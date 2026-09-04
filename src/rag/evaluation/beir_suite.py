"""The public datasets this project is evaluated on, and what others score on them.

Using several removes the main weakness of a single benchmark: a design tuned on
one corpus can look excellent there and mean nothing elsewhere. These four differ
in document length, vocabulary and query style, and none of their labels were
written by us.
"""

from dataclasses import dataclass

_BASE_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"


@dataclass(frozen=True, slots=True)
class BeirDataset:
    name: str
    documents: int
    description: str
    published: dict[str, float]
    """nDCG@10 as reported in the BEIR paper (Thakur et al., 2021)."""

    @property
    def url(self) -> str:
        return f"{_BASE_URL}/{self.name}.zip"


DATASETS: dict[str, BeirDataset] = {
    "scifact": BeirDataset(
        name="scifact",
        documents=5183,
        description="scientific claim verification against paper abstracts",
        published={
            "BM25": 0.665,
            "DPR": 0.318,
            "ANCE": 0.507,
            "TAS-B": 0.643,
            "ColBERT": 0.671,
            "SPLADEv2": 0.693,
        },
    ),
    "nfcorpus": BeirDataset(
        name="nfcorpus",
        documents=3633,
        description="medical information retrieval, long natural-language queries",
        published={
            "BM25": 0.325,
            "DPR": 0.189,
            "ANCE": 0.237,
            "TAS-B": 0.319,
            "ColBERT": 0.305,
            "SPLADEv2": 0.334,
        },
    ),
    "arguana": BeirDataset(
        name="arguana",
        documents=8674,
        description="counter-argument retrieval; the query is itself a paragraph",
        published={
            "BM25": 0.315,
            "DPR": 0.175,
            "ANCE": 0.415,
            "TAS-B": 0.429,
            "ColBERT": 0.233,
            "SPLADEv2": 0.479,
        },
    ),
    "scidocs": BeirDataset(
        name="scidocs",
        documents=25657,
        description="citation prediction from paper titles; hard for every system",
        published={
            "BM25": 0.158,
            "DPR": 0.077,
            "ANCE": 0.122,
            "TAS-B": 0.149,
            "ColBERT": 0.145,
            "SPLADEv2": 0.158,
        },
    ),
}


def resolve(names: str) -> list[BeirDataset]:
    """Turn a comma-separated list into datasets, rejecting unknown names early."""
    requested = [name.strip() for name in names.split(",") if name.strip()]
    unknown = [name for name in requested if name not in DATASETS]
    if unknown:
        raise ValueError(f"unknown dataset(s): {', '.join(unknown)}")
    return [DATASETS[name] for name in requested]
