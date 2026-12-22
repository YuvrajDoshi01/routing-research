"""Validate a frozen routing budget ledger. This module never sends requests."""

from collections.abc import Mapping

ENDPOINTS = ("reference", "alternate")
RESERVE_COLUMNS = (
    "reserve_reference_micros",
    "reserve_alternate_micros",
    "reserve_routing_micros",
)
COST_COLUMNS = (
    "cost_reference_micros",
    "cost_alternate_micros",
    "cost_reference_retry_micros",
    "cost_alternate_retry_micros",
    "cost_routing_micros",
    "cost_audit_reference_micros",
    "cost_audit_alternate_micros",
    "cost_audit_overhead_micros",
)


def _nonnegative_integer(value, field):
    """Accept JSON integers and unsigned ASCII decimal strings from CSV."""
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        return int(value)
    raise ValueError(f"{field} must be a nonnegative integer number of USD microdollars")


def _index(rows, label, columns):
    indexed = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError(f"{label} rows must be mappings")
        prompt_id = row.get("prompt_id")
        if not isinstance(prompt_id, str) or not prompt_id.strip():
            raise ValueError(f"{label} has a missing or invalid prompt_id")
        if prompt_id in indexed:
            raise ValueError(f"{label} duplicates prompt_id {prompt_id!r}")
        parsed = {}
        for col in columns:
            if col not in row:
                raise ValueError(f"{label} prompt {prompt_id!r} is missing {col}")
            parsed[col] = _nonnegative_integer(
                row[col], f"{label} prompt {prompt_id!r} {col}"
            )
        indexed[prompt_id] = parsed
    if not indexed:
        raise ValueError(f"{label} is empty")
    return indexed


def _overrun(amount, target):
    return None if target is None else max(amount - target, 0)


def _configuration(manifest, plan):
    if not isinstance(plan, Mapping):
        raise ValueError("plan must be a mapping")
    target = plan.get("budget_micros")
    if target is not None:
        target = _nonnegative_integer(target, "budget_micros")
    portfolios = plan.get("assignments")
    if not isinstance(portfolios, Mapping) or not portfolios:
        raise ValueError("plan.assignments is required and must be nonempty")
    for policy in portfolios:
        if not isinstance(policy, str) or not policy.strip():
            raise ValueError("policy names must be nonempty strings")
    incremental = plan.get("incremental_routing_policies", ())
    if (not isinstance(incremental, (list, tuple))
            or any(not isinstance(name, str) or name not in portfolios for name in incremental)
            or len(set(incremental)) != len(incremental)):
        raise ValueError("incremental_routing_policies must name distinct policies")
    quotes = _index(
        manifest, "manifest",
        (*RESERVE_COLUMNS, *(f"reserve_routing_{p}_micros" for p in incremental)),
    )
    for policy, assignment in portfolios.items():
        if not isinstance(assignment, Mapping) or assignment.keys() != quotes.keys():
            raise ValueError(f"policy {policy!r} must cover the complete prompt set")
        for prompt_id, endpoint in assignment.items():
            if endpoint not in ENDPOINTS:
                raise ValueError(f"policy {policy!r}: invalid endpoint for {prompt_id!r}")
    return quotes, portfolios, incremental, target


def _reserves(quotes, portfolios, target):
    policies = {}
    for policy, assignment in portfolios.items():
        counts = dict.fromkeys(ENDPOINTS, 0)
        endpoint_reserve = router_reserve = 0
        for prompt_id, endpoint in assignment.items():
            counts[endpoint] += 1
            quote = quotes[prompt_id]
            endpoint_reserve += quote[f"reserve_{endpoint}_micros"]
            router_reserve += quote["reserve_routing_micros"]
            router_reserve += quote.get(f"reserve_routing_{policy}_micros", 0)
        reserved = endpoint_reserve + router_reserve
        policies[policy] = {
            "call_counts": counts,
            "reserved_endpoint_micros": endpoint_reserve,
            "reserved_routing_micros": router_reserve,
            "reserved_total_micros": reserved,
            "reserved_budget_overrun_micros": _overrun(reserved, target),
            "reserved_budget_compliant": None if target is None else reserved <= target,
        }
    return {
        "prompt_count": len(quotes),
        "budget_micros": target,
        "hard_cap_enforced": False,
        "policies": policies,
    }


def analyze_reserves(manifest, plan):
    """Validate the decision-time reservation ledger without any outcomes."""
    quotes, portfolios, _, target = _configuration(manifest, plan)
    return _reserves(quotes, portfolios, target)


def analyze_costs(manifest, outcomes, plan):
    """Compare frozen assignments using complete predispatch and measured charges.

    Each manifest and outcome row has one prompt_id and all RESERVE_COLUMNS or
    COST_COLUMNS, respectively. Endpoint reserves include anticipated retry
    reserves. Endpoint charges exclude separately logged retry charges. Audit
    columns hold actual paired endpoint charges and audit-only overhead.
    No audit dollars enter replay totals.

    plan["assignments"] maps policy names to complete prompt_id -> endpoint
    assignments. plan.get("budget_micros") is a common comparison target.
    Policies named in plan["incremental_routing_policies"] must supply additive
    reserve_routing_<policy>_micros and cost_routing_<policy>_micros fields.
    If plan["report_total_trial_spend"] is true, cost_trial_other_micros must
    identify actual paid trial costs outside the audit ledger, without overlap.
    The candidate and incumbent comparison defaults to names "candidate" and
    "incumbent"; options candidate_policy and incumbent_policy override them.
    """
    quotes, portfolios, incremental, target = _configuration(manifest, plan)
    result = _reserves(quotes, portfolios, target)
    trial_total = plan.get("report_total_trial_spend", False)
    if not isinstance(trial_total, bool):
        raise ValueError("report_total_trial_spend must be a boolean")
    charge_columns = (
        *COST_COLUMNS, *(f"cost_routing_{p}_micros" for p in incremental),
        *(("cost_trial_other_micros",) if trial_total else ()),
    )
    charges = _index(outcomes, "outcomes", charge_columns)
    if charges.keys() != quotes.keys():
        raise ValueError("outcomes must match the complete manifest prompt set")
    policies = result["policies"]
    for policy, assignment in portfolios.items():
        endpoint_cost = retry_cost = router_cost = 0
        reserve_breaches = max_reserve_breach = 0
        for prompt_id, endpoint in assignment.items():
            quote, bill = quotes[prompt_id], charges[prompt_id]
            endpoint_quote = quote[f"reserve_{endpoint}_micros"]
            router_quote = (
                quote["reserve_routing_micros"]
                + quote.get(f"reserve_routing_{policy}_micros", 0)
            )
            endpoint_paid = bill[f"cost_{endpoint}_micros"]
            retry_paid = bill[f"cost_{endpoint}_retry_micros"]
            router_paid = (
                bill["cost_routing_micros"] + bill.get(f"cost_routing_{policy}_micros", 0)
            )
            endpoint_cost += endpoint_paid
            retry_cost += retry_paid
            router_cost += router_paid
            breach = max(
                endpoint_paid + retry_paid + router_paid - endpoint_quote - router_quote,
                0,
            )
            reserve_breaches += breach > 0
            max_reserve_breach = max(max_reserve_breach, breach)
        observed = endpoint_cost + retry_cost + router_cost
        policies[policy].update(
            observed_endpoint_micros=endpoint_cost,
            observed_retry_micros=retry_cost,
            observed_routing_micros=router_cost,
            observed_selected_replay_micros=observed,
            observed_budget_overrun_micros=_overrun(observed, target),
            observed_budget_compliant=None if target is None else observed <= target,
            reservation_overrun_prompt_count=reserve_breaches,
            largest_reservation_overrun_micros=max_reserve_breach,
        )

    audit = {
        "reference_micros": sum(c["cost_audit_reference_micros"] for c in charges.values()),
        "alternate_micros": sum(c["cost_audit_alternate_micros"] for c in charges.values()),
        "overhead_micros": sum(c["cost_audit_overhead_micros"] for c in charges.values()),
    }
    audit["total_micros"] = sum(audit.values())
    comparison = {}
    if isinstance(plan.get("candidate_policy", "candidate"), str) and isinstance(
        plan.get("incumbent_policy", "incumbent"), str
    ):
        candidate = policies.get(plan.get("candidate_policy", "candidate"))
        incumbent = policies.get(plan.get("incumbent_policy", "incumbent"))
        if candidate is not None and incumbent is not None:
            comparison = {
                "reserved_candidate_minus_incumbent_micros": (
                    candidate["reserved_total_micros"] - incumbent["reserved_total_micros"]
                ),
                "observed_candidate_minus_incumbent_micros": (
                    candidate["observed_selected_replay_micros"]
                    - incumbent["observed_selected_replay_micros"]
                ),
            }
    result["paired_audit"] = audit
    result["comparison"] = comparison
    if trial_total:
        other = sum(c["cost_trial_other_micros"] for c in charges.values())
        result["actual_trial_paid"] = {
            "paired_audit_micros": audit["total_micros"],
            "other_disjoint_micros": other,
            "total_micros": audit["total_micros"] + other,
        }
    return result
