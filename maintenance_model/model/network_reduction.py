"""Network-reduction variants shared by the maintenance-model runners.

Case names follow ``network_disaggregation/grid/pipeline_config.py``:
``<method>_without_A3_<k>k``, where ``electrical_spectral`` carries its
similarity measure, i.e.
``electrical_spectral_dc_effective_reactance_without_A3_<k>k``.
"""

from __future__ import annotations

from collections.abc import Mapping

# Same methods and similarity measure as network_disaggregation's
# METHODS and SIMILARITY.
NETWORK_REDUCTION_VARIANTS = (
    "electrical_spectral",
    "res_ward",
    "hybrid_ward",
    "res_spectral",
    "hybrid_spectral",
    "cnm_admittance",
)
ELECTRICAL_SPECTRAL_SIMILARITY = "dc_effective_reactance"
DEFAULT_NETWORK_REDUCTION_VARIANT = "res_ward"
MODEL_BUDGETS: Mapping[str, int] = {"k128": 128, "k256": 256}


def network_case_family(variant: str) -> str:
    """Return the case name of ``variant`` without its AC-node budget."""
    if variant not in NETWORK_REDUCTION_VARIANTS:
        raise ValueError(f"Unknown network-reduction variant {variant!r}.")
    token = f"{variant}_{ELECTRICAL_SPECTRAL_SIMILARITY}" if variant == "electrical_spectral" else variant
    return f"{token}_without_A3"


def network_case_name(variant: str, model_alias: str) -> str:
    """Return the maintenance case name of one variant and k128/k256 budget."""
    return f"{network_case_family(variant)}_{MODEL_BUDGETS[model_alias]}k"


NETWORK_REDUCTION_MODEL_NAMES: Mapping[str, Mapping[str, str]] = {
    variant: {alias: network_case_name(variant, alias) for alias in MODEL_BUDGETS}
    for variant in NETWORK_REDUCTION_VARIANTS
}

# Warm-start directories keep the default variant unqualified; others carry a
# short code so that Windows paths stay below the length limit.
_WARM_START_VARIANT_CODES = {"cnm_admittance": "cnm_adm"}

_MODEL_ALIAS_TOKENS = {
    "128": "k128",
    "128k": "k128",
    "k128": "k128",
    "256": "k256",
    "256k": "k256",
    "k256": "k256",
}


def _token(value: str) -> str:
    return "".join(character for character in str(value).lower() if character.isalnum())


def normalize_network_reduction_variant(value: str) -> str:
    """Accept a method name or its case family, case- and separator-insensitive."""
    token = _token(value)
    aliases = {
        **{_token(network_case_family(variant)): variant for variant in NETWORK_REDUCTION_VARIANTS},
        **{_token(variant): variant for variant in NETWORK_REDUCTION_VARIANTS},
    }
    if token not in aliases:
        allowed = ", ".join(NETWORK_REDUCTION_VARIANTS)
        raise ValueError(
            f"Unknown network-reduction variant {value!r}; use one of {allowed}."
        )
    return aliases[token]


def model_names_for_variant(value: str) -> dict[str, str]:
    """Return an independent mapping from network-size aliases to the exact reduction inputs."""
    variant = normalize_network_reduction_variant(value)
    return dict(NETWORK_REDUCTION_MODEL_NAMES[variant])


def normalize_model_alias(value: str, *, network_reduction_variant: str) -> str:
    """Resolve a study grid name or size alias within the requested reduction family."""
    variant = normalize_network_reduction_variant(network_reduction_variant)
    token = _token(value)
    if token in _MODEL_ALIAS_TOKENS:
        return _MODEL_ALIAS_TOKENS[token]

    for candidate_variant, model_names in NETWORK_REDUCTION_MODEL_NAMES.items():
        for alias, model_name in model_names.items():
            if token != _token(model_name):
                continue
            if candidate_variant != variant:
                raise ValueError(
                    f"Model name {value!r} belongs to network-reduction variant "
                    f"{candidate_variant!r}, not {variant!r}."
                )
            return alias

    raise ValueError(f"Unknown model alias {value!r}; use k128 or k256.")


def warm_start_input_namespace(
    *,
    network_reduction_variant: str,
    model_alias: str,
    national: bool,
) -> str:
    """Choose a schedule directory that distinguishes grid resolution, reduction method and national dispatch."""
    variant = normalize_network_reduction_variant(network_reduction_variant)
    base = "national" if national else str(model_alias)
    if variant == DEFAULT_NETWORK_REDUCTION_VARIANT:
        return base
    return f"{base}_{_WARM_START_VARIANT_CODES.get(variant, variant)}"
