"""causal-do: Interventional Causal Twin & Counterfactual Incident Attribution Engine."""

from __future__ import annotations

from .attribution import compute_pn_ps, shapley_fault_attribution
from .backdoor import (
    backdoor_adjust,
    find_minimal_backdoor_set,
    is_d_separated,
    satisfies_backdoor,
)
from .counterfactual import CounterfactualResult, abduct_noise, counterfactual_replay
from .surgery import (
    CausalNode,
    StructuralCausalModel,
    SurgeryTrace,
    average_causal_effect,
    do_surgery,
)

__version__ = "0.1.2"

CAPABILITY_LINEAGE: dict[str, object] = {
    "prototype": "PROTO-V49-01",
    "package": "causal-do",
    "version": __version__,
    "ideas": {
        "CAP-312": {
            "name": "do-Trace",
            "tier": "GREEN Top-5 ROI #1",
            "module": "causal_do.surgery",
            "capability": "SCM DAG graph surgery removing incoming edges of do(X=x), interventional distribution, and ACE.",
        },
        "CAP-313": {
            "name": "Counterfact-Replay",
            "tier": "BLUE",
            "module": "causal_do.counterfactual",
            "capability": "Pearl 3-step Abduction-Action-Prediction recovering exogenous noise U from incident trace.",
        },
        "CAP-314": {
            "name": "Simpson-Shield",
            "tier": "BLUE",
            "module": "causal_do.backdoor",
            "capability": "Bayes-Ball d-separation and minimal backdoor confounder adjustment set solver.",
        },
        "CAP-315": {
            "name": "Shapley-Fault",
            "tier": "BLUE",
            "module": "causal_do.attribution",
            "capability": "Interventional Shapley fault attribution and Probability of Necessity (PN) / Sufficiency (PS).",
        },
    },
}

__all__ = [
    "CAPABILITY_LINEAGE",
    "CausalNode",
    "CounterfactualResult",
    "StructuralCausalModel",
    "SurgeryTrace",
    "__version__",
    "abduct_noise",
    "average_causal_effect",
    "backdoor_adjust",
    "compute_pn_ps",
    "counterfactual_replay",
    "do_surgery",
    "find_minimal_backdoor_set",
    "is_d_separated",
    "satisfies_backdoor",
    "shapley_fault_attribution",
]
