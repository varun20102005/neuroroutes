"""Execution graph node library, pathway templates, and budget-aware graph planner."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from neuroroute.config import NeuroRouteConfig
from neuroroute.signals import RiskAssessment
from neuroroute.tracker import TemplateStats

if TYPE_CHECKING:
    from neuroroute.tracker import Tracker


@dataclass(frozen=True)
class NodeSpec:
    """Declarative specification of a computational node in the library."""

    node_type: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    model_role: str | None
    default_tokens_in: int
    default_tokens_out: int
    default_cost_usd: float
    default_latency_ms: float
    description: str


# Documented prior defaults per node type before empirical tracker averages exist.
NODE_LIBRARY: dict[str, NodeSpec] = {
    "llm_small": NodeSpec(
        node_type="llm_small",
        inputs=("query", "passages"),
        outputs=("answer",),
        model_role="small",
        default_tokens_in=100,
        default_tokens_out=60,
        default_cost_usd=0.000026,
        default_latency_ms=280.0,
        description="Fast low-cost small model generation node.",
    ),
    "llm_mid": NodeSpec(
        node_type="llm_mid",
        inputs=("query", "passages"),
        outputs=("answer",),
        model_role="mid",
        default_tokens_in=320,
        default_tokens_out=200,
        default_cost_usd=0.000168,
        default_latency_ms=520.0,
        description="Mid-tier 70B-class open model generation node.",
    ),
    "llm_large": NodeSpec(
        node_type="llm_large",
        inputs=("query", "passages"),
        outputs=("answer",),
        model_role="large",
        default_tokens_in=400,
        default_tokens_out=280,
        default_cost_usd=0.002700,
        default_latency_ms=1250.0,
        description="High-capacity frontier/second-provider model generation node.",
    ),
    "retriever": NodeSpec(
        node_type="retriever",
        inputs=("query",),
        outputs=("passages",),
        model_role=None,
        default_tokens_in=0,
        default_tokens_out=0,
        default_cost_usd=0.0,
        default_latency_ms=25.0,
        description="Local vector store cosine similarity passage retriever.",
    ),
    "calculator_tool": NodeSpec(
        node_type="calculator_tool",
        inputs=("query", "answer"),
        outputs=("calc_result", "calc_expression"),
        model_role="small",
        default_tokens_in=45,
        default_tokens_out=15,
        default_cost_usd=0.000008,
        default_latency_ms=60.0,
        description="AST-safe arithmetic evaluator with optional expression extraction.",
    ),
    "grounding_check": NodeSpec(
        node_type="grounding_check",
        inputs=("answer", "passages"),
        outputs=("grounding_result",),
        model_role=None,
        default_tokens_in=0,
        default_tokens_out=0,
        default_cost_usd=0.0,
        default_latency_ms=15.0,
        description="Claim-by-claim grounding check against retrieved passages.",
    ),
    "math_recompute_check": NodeSpec(
        node_type="math_recompute_check",
        inputs=("query", "answer", "calc_result"),
        outputs=("math_check_result",),
        model_role=None,
        default_tokens_in=0,
        default_tokens_out=0,
        default_cost_usd=0.0,
        default_latency_ms=5.0,
        description="Compares model answer against AST calculator recomputation.",
    ),
    "independent_verifier": NodeSpec(
        node_type="independent_verifier",
        inputs=("query", "answer", "passages"),
        outputs=("verifier_result",),
        model_role="verifier",
        default_tokens_in=360,
        default_tokens_out=90,
        default_cost_usd=0.000608,
        default_latency_ms=620.0,
        description="Second-provider independent verification judge returning JSON verdict.",
    ),
    "risk_gate": NodeSpec(
        node_type="risk_gate",
        inputs=("query",),
        outputs=("risk_assessment",),
        model_role=None,
        default_tokens_in=0,
        default_tokens_out=0,
        default_cost_usd=0.0,
        default_latency_ms=5.0,
        description="Domain safety detector forcing mandatory verification for risky queries.",
    ),
    "confidence_check": NodeSpec(
        node_type="confidence_check",
        inputs=("answer", "grounding_result", "math_check_result", "verifier_result"),
        outputs=("confidence_result",),
        model_role="small",
        default_tokens_in=100,
        default_tokens_out=60,
        default_cost_usd=0.000026,
        default_latency_ms=220.0,
        description="Combines evidence signals (and optional sample agreement) into confidence.",
    ),
}

NODE_TYPES = frozenset(NODE_LIBRARY.keys())

# Documented prior accuracy defaults per (query_type, graph_name) before benchmark stats exist.
PRIOR_ACCURACY: dict[tuple[str, str], float] = {
    ("simple_factual", "simple_fast"): 0.84,
    ("simple_factual", "simple_verified"): 0.91,
    ("simple_factual", "simple_verified_strong"): 0.94,
    ("document_question", "doc_standard"): 0.86,
    ("document_question", "doc_verified"): 0.93,
    ("document_question", "doc_verified_strong"): 0.95,
    ("math_problem", "math_standard"): 0.72,
    ("math_problem", "math_verified"): 0.87,
    ("math_problem", "math_full"): 0.94,
    ("complex_reasoning", "reasoning_standard"): 0.85,
    ("complex_reasoning", "reasoning_verified"): 0.92,
    ("risky", "risky_verified"): 0.88,
    ("risky", "risky_full"): 0.94,
}


@dataclass(frozen=True)
class GraphNode:
    """Single node inside a directed execution graph."""

    node_id: str
    node_type: str
    depends_on: tuple[str, ...] = ()
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.node_type not in NODE_LIBRARY:
            raise ValueError(f"Unknown node_type: {self.node_type}")

    @property
    def spec(self) -> NodeSpec:
        """Return declarative NodeSpec for this node."""
        return NODE_LIBRARY[self.node_type]


@dataclass(frozen=True)
class PathwayTemplate:
    """Named DAG template composed from the node library."""

    name: str
    query_types: tuple[str, ...]
    tier: int
    nodes: tuple[GraphNode, ...]
    description: str

    def has_verifier(self) -> bool:
        """Return True if pathway includes an independent verifier node."""
        return any(node.node_type == "independent_verifier" for node in self.nodes)

    def topological_waves(self) -> list[tuple[GraphNode, ...]]:
        """Group nodes into dependency waves that can execute in parallel."""
        remaining = {node.node_id: node for node in self.nodes}
        completed: set[str] = set()
        waves: list[tuple[GraphNode, ...]] = []
        while remaining:
            ready = [
                node
                for node in self.nodes
                if node.node_id in remaining and all(dep in completed for dep in node.depends_on)
            ]
            if not ready:
                raise ValueError(f"Cycle or missing dependency in template '{self.name}'")
            waves.append(tuple(ready))
            for node in ready:
                completed.add(node.node_id)
                remaining.pop(node.node_id)
        return waves


@dataclass(frozen=True)
class CandidateEvaluation:
    """Cost, latency, and accuracy estimate for a candidate pathway."""

    template: PathwayTemplate
    estimated_cost_usd: float
    estimated_latency_ms: float
    expected_accuracy: float
    accepted: bool
    rejection_reason: str | None = None


@dataclass(frozen=True)
class PlanResult:
    """Output of the budget-aware graph planner."""

    chosen: PathwayTemplate
    estimated_cost_usd: float
    estimated_latency_ms: float
    expected_accuracy: float
    rejected_candidates: tuple[dict[str, Any], ...]
    budget_exceeded: bool = False
    budget_warning: str | None = None
    estimate_source: str = "prior_default"


def build_template_catalog() -> dict[str, PathwayTemplate]:
    """Construct the 8 base pathway templates from the node library."""
    templates = [
        PathwayTemplate(
            name="simple_fast",
            query_types=("simple_factual",),
            tier=0,
            description="Small model followed by sample-agreement confidence check.",
            nodes=(
                GraphNode("gen", "llm_small"),
                GraphNode("conf", "confidence_check", ("gen",), {"sample_agreement": True}),
            ),
        ),
        PathwayTemplate(
            name="simple_verified",
            query_types=("simple_factual",),
            tier=1,
            description="Mid model checked by independent verifier and confidence check.",
            nodes=(
                GraphNode("gen", "llm_mid"),
                GraphNode("verify", "independent_verifier", ("gen",)),
                GraphNode("conf", "confidence_check", ("gen", "verify"), {"sample_agreement": False}),
            ),
        ),
        PathwayTemplate(
            name="doc_standard",
            query_types=("document_question",),
            tier=0,
            description="Retriever, mid model, claim grounding check, and confidence check.",
            nodes=(
                GraphNode("retrieve", "retriever"),
                GraphNode("gen", "llm_mid", ("retrieve",)),
                GraphNode("ground", "grounding_check", ("retrieve", "gen")),
                GraphNode("conf", "confidence_check", ("gen", "ground"), {"sample_agreement": False}),
            ),
        ),
        PathwayTemplate(
            name="doc_verified",
            query_types=("document_question",),
            tier=1,
            description="Retriever, large model, parallel grounding & independent verifier, confidence check.",
            nodes=(
                GraphNode("retrieve", "retriever"),
                GraphNode("gen", "llm_large", ("retrieve",)),
                GraphNode("ground", "grounding_check", ("retrieve", "gen")),
                GraphNode("verify", "independent_verifier", ("retrieve", "gen")),
                GraphNode("conf", "confidence_check", ("gen", "ground", "verify"), {"sample_agreement": False}),
            ),
        ),
        PathwayTemplate(
            name="math_standard",
            query_types=("math_problem",),
            tier=0,
            description="Small model, AST calculator tool, math recompute check, and confidence check.",
            nodes=(
                GraphNode("gen", "llm_small"),
                GraphNode("calc", "calculator_tool", ("gen",)),
                GraphNode("recompute", "math_recompute_check", ("gen", "calc")),
                GraphNode("conf", "confidence_check", ("gen", "recompute"), {"sample_agreement": True}),
            ),
        ),
        PathwayTemplate(
            name="math_verified",
            query_types=("math_problem",),
            tier=1,
            description="Mid model, parallel calculator & independent verifier, math recompute check.",
            nodes=(
                GraphNode("gen", "llm_mid"),
                GraphNode("calc", "calculator_tool", ("gen",)),
                GraphNode("verify", "independent_verifier", ("gen",)),
                GraphNode("recompute", "math_recompute_check", ("gen", "calc")),
                GraphNode("conf", "confidence_check", ("gen", "recompute", "verify"), {"sample_agreement": False}),
            ),
        ),
        PathwayTemplate(
            name="reasoning_standard",
            query_types=("complex_reasoning",),
            tier=0,
            description="Mid model, independent verifier, confidence check, and conditional large model if low confidence.",
            nodes=(
                GraphNode("gen", "llm_mid"),
                GraphNode("verify", "independent_verifier", ("gen",)),
                GraphNode("conf", "confidence_check", ("gen", "verify"), {"sample_agreement": False}),
                GraphNode(
                    "escalate_large",
                    "llm_large",
                    ("conf",),
                    {"conditional_on": "low_confidence"},
                ),
            ),
        ),
        PathwayTemplate(
            name="risky_verified",
            query_types=("risky",),
            tier=0,
            description="Parallel risk gate & retrieval, mid model, parallel grounding & mandatory verifier.",
            nodes=(
                GraphNode("risk", "risk_gate"),
                GraphNode("retrieve", "retriever"),
                GraphNode("gen", "llm_mid", ("risk", "retrieve")),
                GraphNode("ground", "grounding_check", ("retrieve", "gen")),
                GraphNode("verify", "independent_verifier", ("risk", "retrieve", "gen")),
                GraphNode("conf", "confidence_check", ("gen", "ground", "verify"), {"sample_agreement": False}),
            ),
        ),
    ]
    return {t.name: t for t in templates}


_STRONG_VARIANT_NAMES: dict[str, str] = {
    "math_verified": "math_full",
    "reasoning_standard": "reasoning_verified",
    "risky_verified": "risky_full",
}


def make_stronger_variant(template: PathwayTemplate) -> PathwayTemplate | None:
    """Return a parameterised stronger variant of template by upgrading its model node."""
    upgraded_nodes: list[GraphNode] = []
    changed = False
    for node in template.nodes:
        if node.params.get("conditional_on"):
            # Unconditional upgrade supersedes conditional fallback node.
            changed = True
            continue
        if node.node_type == "llm_small" and not changed:
            upgraded_nodes.append(
                GraphNode(node.node_id, "llm_mid", node.depends_on, dict(node.params))
            )
            changed = True
        elif node.node_type == "llm_mid" and not changed:
            upgraded_nodes.append(
                GraphNode(node.node_id, "llm_large", node.depends_on, dict(node.params))
            )
            changed = True
        else:
            upgraded_nodes.append(node)

    if not changed:
        return None

    variant_name = _STRONG_VARIANT_NAMES.get(template.name, f"{template.name}_strong")
    return PathwayTemplate(
        name=variant_name,
        query_types=template.query_types,
        tier=template.tier + 1,
        nodes=tuple(upgraded_nodes),
        description=f"Stronger parameterised variant of {template.name}.",
    )


def _estimate_node_with_source(
    node: GraphNode,
    config: NeuroRouteConfig,
    *,
    node_stats: Mapping[str, tuple[float, float]] | None = None,
    answer_role: str = "small",
) -> tuple[float, float, str]:
    """Return (cost_usd, latency_ms, estimate_source) for a node."""
    spec = node.spec
    if node.node_type == "confidence_check":
        if not node.params.get("sample_agreement", False):
            return 0.0, 5.0, "prior_default"
        eff_role = answer_role if answer_role in config.models else "small"
        model_id = config.models[eff_role].model
        configured_cost = config.estimate_cost(
            model_id,
            spec.default_tokens_in,
            spec.default_tokens_out,
        )
        prior_cost = configured_cost if configured_cost > 0 else spec.default_cost_usd
        if node_stats:
            for key in (
                f"confidence_check_sample::{model_id}",
                "confidence_check_sample",
                "confidence_check",
            ):
                if key in node_stats:
                    emp_cost, emp_lat = node_stats[key]
                    if emp_cost > 0 or emp_lat > 0:
                        cost = emp_cost if emp_cost > 0 else prior_cost
                        lat = emp_lat if emp_lat > 0 else spec.default_latency_ms
                        return cost, lat, "measured"
        return prior_cost, spec.default_latency_ms, "prior_default"

    model_id = (
        config.models[spec.model_role].model
        if spec.model_role is not None and spec.model_role in config.models
        else None
    )
    prior_cost = spec.default_cost_usd
    if model_id is not None:
        configured_cost = config.estimate_cost(
            model_id,
            spec.default_tokens_in,
            spec.default_tokens_out,
        )
        if configured_cost > 0:
            prior_cost = configured_cost

    if node_stats:
        lookup_keys = [f"{node.node_type}::{model_id}"] if model_id else []
        lookup_keys.append(node.node_type)
        for key in lookup_keys:
            if key in node_stats:
                emp_cost, emp_lat = node_stats[key]
                if emp_cost > 0 or emp_lat > 0:
                    cost = emp_cost if emp_cost > 0 else prior_cost
                    lat = emp_lat if emp_lat > 0 else spec.default_latency_ms
                    return cost, lat, "measured"

    return prior_cost, spec.default_latency_ms, "prior_default"


def estimate_node_cost_and_latency(
    node: GraphNode,
    config: NeuroRouteConfig,
    *,
    node_stats: Mapping[str, tuple[float, float]] | None = None,
    answer_role: str = "small",
) -> tuple[float, float]:
    """Return (cost_usd, latency_ms) for a node from non-mock tracker averages or priors."""
    cost, lat, _ = _estimate_node_with_source(
        node,
        config,
        node_stats=node_stats,
        answer_role=answer_role,
    )
    return cost, lat


class GraphPlanner:
    """Budget-aware planner selecting among execution graph templates."""

    def __init__(
        self,
        config: NeuroRouteConfig,
        *,
        catalog: dict[str, PathwayTemplate] | None = None,
        empirical_stats: dict[tuple[str, str], TemplateStats] | None = None,
        node_stats: dict[str, tuple[float, float]] | None = None,
    ) -> None:
        self._config = config
        self._catalog = catalog or build_template_catalog()
        self._empirical_stats = empirical_stats or {}
        self._node_stats = node_stats or {}

    def update_stats(
        self,
        stats: dict[tuple[str, str], TemplateStats],
        node_stats: dict[str, tuple[float, float]] | None = None,
    ) -> None:
        """Refresh empirical tracker averages for cost, latency, and accuracy."""
        self._empirical_stats = dict(stats)
        if node_stats is not None:
            self._node_stats = dict(node_stats)

    def update_from_tracker(self, tracker: Tracker) -> None:
        """Load template and node averages directly from a Tracker instance."""
        self.update_stats(tracker.get_template_stats(), tracker.get_node_stats())

    def get_template(self, name: str) -> PathwayTemplate:
        """Look up a pathway template or generated stronger variant by name."""
        if name in self._catalog:
            return self._catalog[name]
        for tpl in self._catalog.values():
            stronger = make_stronger_variant(tpl)
            if stronger is not None and stronger.name == name:
                return stronger
        raise KeyError(f"Unknown pathway template: {name}")

    @staticmethod
    def _template_answer_role(template: PathwayTemplate) -> str:
        fallback = "small"
        for node in template.nodes:
            if node.node_type.startswith("llm_"):
                role = node.node_type.removeprefix("llm_")
                if not node.params.get("conditional_on"):
                    return role
                fallback = role
        return fallback

    @staticmethod
    def _template_has_evidence_check(template: PathwayTemplate) -> bool:
        return any(
            node.node_type in {"math_recompute_check", "grounding_check"}
            for node in template.nodes
        )

    def _estimate_from_nodes_and_priors(
        self,
        template: PathwayTemplate,
    ) -> tuple[float, float, str]:
        waves = template.topological_waves()
        answer_role = self._template_answer_role(template)
        has_evidence = self._template_has_evidence_check(template)
        gen_wave_idx: int | None = None
        for idx, wave in enumerate(waves):
            if any(
                n.node_type.startswith("llm_") and not n.params.get("conditional_on")
                for n in wave
            ):
                gen_wave_idx = idx
                break

        sample_node = next(
            (
                n
                for n in template.nodes
                if n.node_type == "confidence_check" and n.params.get("sample_agreement", False)
            ),
            None,
        )
        sample_cost = 0.0
        sample_lat = 0.0
        sample_src = "prior_default"
        sample_weight = 0.0
        sample_parallel = False
        if sample_node is not None:
            sample_cost, sample_lat, sample_src = _estimate_node_with_source(
                sample_node,
                self._config,
                node_stats=self._node_stats,
                answer_role=answer_role,
            )
            if self._config.confidence.conditional_sample_agreement and has_evidence:
                # Conditional sampling skips second call when strong evidence passes.
                sample_weight = 0.25
                sample_parallel = False
            else:
                sample_weight = 1.0
                sample_parallel = bool(
                    self._config.confidence.parallel_sample_agreement and gen_wave_idx is not None
                )

        total_cost = 0.0
        total_latency = 0.0
        node_sources: list[str] = []

        for idx, wave in enumerate(waves):
            wave_latency = 0.0
            for node in wave:
                if node.node_type == "confidence_check":
                    if sample_node is not None and not sample_parallel:
                        node_cost = sample_cost * sample_weight
                        node_lat = max(5.0, sample_lat * sample_weight)
                        if sample_weight > 0.0:
                            node_sources.append(sample_src)
                    else:
                        node_cost, node_lat = 0.0, 5.0
                else:
                    node_cost, node_lat, node_src = _estimate_node_with_source(
                        node,
                        self._config,
                        node_stats=self._node_stats,
                        answer_role=answer_role,
                    )
                    if node.spec.model_role is not None:
                        node_sources.append(node_src)

                # Conditional low-confidence fallback nodes only run on ~25% of queries.
                weight = 0.25 if node.params.get("conditional_on") else 1.0
                total_cost += node_cost * weight
                wave_latency = max(wave_latency, node_lat * weight)

            if sample_node is not None and sample_parallel and idx == gen_wave_idx:
                total_cost += sample_cost
                wave_latency = max(wave_latency, sample_lat)
                node_sources.append(sample_src)

            total_latency += wave_latency

        if not node_sources or all(src == "prior_default" for src in node_sources):
            agg_source = "prior_default"
        elif all(src == "measured" for src in node_sources):
            agg_source = "measured_nodes"
        else:
            agg_source = "mixed_measured_and_prior"

        return round(total_cost, 6), round(total_latency, 1), agg_source

    def _estimate_prior_cost_and_latency(self, template: PathwayTemplate) -> tuple[float, float]:
        cost, lat, _ = self._estimate_from_nodes_and_priors(template)
        return cost, lat

    def estimate_template_with_source(
        self,
        query_type: str,
        template: PathwayTemplate,
    ) -> tuple[float, float, float, str]:
        """Return (estimated_cost_usd, estimated_latency_ms, expected_accuracy, estimate_source)."""
        prior_cost, prior_latency, node_source = self._estimate_from_nodes_and_priors(template)
        prior_acc = PRIOR_ACCURACY.get((query_type, template.name), 0.75 + 0.05 * template.tier)

        stat = self._empirical_stats.get((query_type, template.name))
        if stat is not None and stat.count >= 3 and stat.avg_cost_usd > 0 and stat.avg_latency_ms > 0:
            acc = stat.accuracy if stat.accuracy is not None else prior_acc
            return (
                round(stat.avg_cost_usd, 6),
                round(stat.avg_latency_ms, 1),
                round(min(0.99, max(0.0, acc)), 4),
                "measured_template",
            )

        return prior_cost, prior_latency, round(min(0.99, prior_acc), 4), node_source

    def estimate_template(
        self,
        query_type: str,
        template: PathwayTemplate,
    ) -> tuple[float, float, float]:
        """Return (estimated_cost_usd, estimated_latency_ms, expected_accuracy)."""
        cost, lat, acc, _ = self.estimate_template_with_source(query_type, template)
        return cost, lat, acc

    def _candidates_for_query_type(self, query_type: str) -> list[PathwayTemplate]:
        base_candidates = [
            tpl for tpl in self._catalog.values() if query_type in tpl.query_types
        ]
        if not base_candidates:
            base_candidates = [self._catalog["reasoning_standard"]]

        by_signature: dict[tuple[tuple[str, str], ...], PathwayTemplate] = {}
        ordered: list[PathwayTemplate] = []
        for tpl in base_candidates:
            sig = tuple((n.node_id, n.node_type) for n in tpl.nodes)
            if sig not in by_signature:
                by_signature[sig] = tpl
                ordered.append(tpl)

        for tpl in base_candidates:
            stronger = make_stronger_variant(tpl)
            if stronger is None:
                continue
            sig = tuple((n.node_id, n.node_type) for n in stronger.nodes)
            if sig not in by_signature and stronger.name not in {t.name for t in ordered}:
                by_signature[sig] = stronger
                ordered.append(stronger)

        return sorted(ordered, key=lambda t: t.tier)

    def has_candidate(
        self,
        query_type: str,
        risk: RiskAssessment,
        *,
        excluded_templates: set[str] | None = None,
        min_tier: int = 0,
        max_tier: int | None = None,
    ) -> bool:
        """Return True if at least one unexecuted risk-compliant candidate exists."""
        excluded = excluded_templates or set()
        for tpl in self._candidates_for_query_type(query_type):
            if tpl.name in excluded or tpl.tier < min_tier:
                continue
            if max_tier is not None and tpl.tier > max_tier:
                continue
            if risk.is_risky and not tpl.has_verifier():
                continue
            return True
        return False

    def plan(
        self,
        query_type: str,
        risk: RiskAssessment,
        *,
        max_cost_usd: float | None = None,
        max_latency_ms: float | None = None,
        excluded_templates: set[str] | None = None,
        min_tier: int = 0,
        max_tier: int | None = None,
    ) -> PlanResult:
        """Select the highest expected-accuracy pathway within budget and risk rules."""
        cost_limit = (
            self._config.budget_defaults.max_cost_usd
            if max_cost_usd is None
            else max_cost_usd
        )
        latency_limit = (
            self._config.budget_defaults.max_latency_ms
            if max_latency_ms is None
            else max_latency_ms
        )
        excluded = excluded_templates or set()
        candidates = self._candidates_for_query_type(query_type)

        accepted: list[tuple[CandidateEvaluation, str]] = []
        raw_rejections: list[tuple[PathwayTemplate, float, float, float, str, str, str]] = []
        risk_compliant: list[tuple[CandidateEvaluation, str]] = []

        for tpl in candidates:
            est_cost, est_lat, exp_acc, est_src = self.estimate_template_with_source(query_type, tpl)
            code: str | None = None
            base_reason: str | None = None

            if tpl.name in excluded:
                code = "excluded"
                base_reason = "already executed in prior attempt"
            elif tpl.tier < min_tier:
                code = "below_floor"
                base_reason = f"tier {tpl.tier} below escalation floor {min_tier}"
            elif max_tier is not None and tpl.tier > max_tier:
                code = "above_target_tier"
                base_reason = f"tier {tpl.tier} above target tier {max_tier}"
            elif risk.is_risky and not tpl.has_verifier():
                code = "risk_gate"
                base_reason = "risk gate requires independent verifier"

            if base_reason is None:
                eval_item = CandidateEvaluation(tpl, est_cost, est_lat, exp_acc, True)
                risk_compliant.append((eval_item, est_src))
                if est_cost > cost_limit:
                    code = "cost_budget"
                    base_reason = f"exceeds cost budget (${est_cost:.6f} > ${cost_limit:.6f})"
                elif est_lat > latency_limit:
                    code = "latency_budget"
                    base_reason = f"exceeds latency budget ({est_lat:.0f}ms > {latency_limit:.0f}ms)"

            if base_reason is not None and code is not None:
                raw_rejections.append((tpl, est_cost, est_lat, exp_acc, est_src, code, base_reason))
            else:
                accepted.append((CandidateEvaluation(tpl, est_cost, est_lat, exp_acc, True), est_src))

        if accepted:
            chosen_eval, c_src = max(
                accepted,
                key=lambda item: (
                    item[0].expected_accuracy,
                    -item[0].estimated_cost_usd,
                    -item[0].estimated_latency_ms,
                ),
            )
            budget_exceeded = False
            budget_warning = None
            for cand, cand_src in accepted:
                if cand.template.name != chosen_eval.template.name:
                    raw_rejections.append(
                        (
                            cand.template,
                            cand.estimated_cost_usd,
                            cand.estimated_latency_ms,
                            cand.expected_accuracy,
                            cand_src,
                            "lower_accuracy",
                            "lower expected accuracy or higher cost at equal accuracy",
                        )
                    )
        else:
            pool = (
                risk_compliant
                if risk_compliant
                else [
                    (
                        CandidateEvaluation(
                            tpl,
                            *self.estimate_template(query_type, tpl),
                            True,
                        ),
                        self.estimate_template_with_source(query_type, tpl)[3],
                    )
                    for tpl in candidates
                ]
            )
            chosen_eval, c_src = min(
                pool,
                key=lambda item: (item[0].estimated_cost_usd, item[0].estimated_latency_ms),
            )
            budget_exceeded = True
            budget_warning = (
                f"All pathways exceeded budget (max_cost=${cost_limit:.6f}, "
                f"max_latency={latency_limit:.0f}ms); falling back to cheapest "
                f"compliant pathway '{chosen_eval.template.name}' "
                f"(${chosen_eval.estimated_cost_usd:.6f}, {chosen_eval.estimated_latency_ms:.0f}ms)."
            )

        rejected: list[dict[str, Any]] = []
        c_name = chosen_eval.template.name
        c_cost = chosen_eval.estimated_cost_usd
        c_lat = chosen_eval.estimated_latency_ms
        c_acc = chosen_eval.expected_accuracy
        for tpl, est_cost, est_lat, exp_acc, est_src, code, base_reason in raw_rejections:
            if tpl.name == c_name:
                continue
            delta_cost = est_cost - c_cost
            delta_lat = est_lat - c_lat
            delta_acc = exp_acc - c_acc
            if code in {"cost_budget", "latency_budget"}:
                reason = (
                    f"{base_reason}; vs chosen '{c_name}' "
                    f"({delta_cost:+.6f} USD cost, {delta_lat:+.1f}ms latency, "
                    f"{delta_acc:+.2f} expected accuracy) [{est_src}]"
                )
            elif code == "above_target_tier":
                reason = (
                    f"deferred tier {tpl.tier} (> target tier {max_tier}): "
                    f"est ${est_cost:.6f} ({delta_cost:+.6f} USD vs '{c_name}'), "
                    f"{est_lat:.1f}ms ({delta_lat:+.1f}ms), "
                    f"expected_accuracy {exp_acc:.2f} ({delta_acc:+.2f}); "
                    f"used only on escalation [{est_src}]"
                )
            elif code == "lower_accuracy":
                reason = (
                    f"lower expected accuracy than chosen '{c_name}' "
                    f"({exp_acc:.2f} vs {c_acc:.2f}; "
                    f"cost ${est_cost:.6f} vs ${c_cost:.6f}, "
                    f"latency {est_lat:.1f}ms vs {c_lat:.1f}ms) [{est_src}]"
                )
            else:
                reason = (
                    f"{base_reason} (vs chosen '{c_name}': "
                    f"cost ${c_cost:.6f}, latency {c_lat:.1f}ms, expected_accuracy {c_acc:.2f}) [{est_src}]"
                )
            rejected.append(
                {
                    "graph": tpl.name,
                    "tier": tpl.tier,
                    "estimated_cost_usd": est_cost,
                    "estimated_latency_ms": est_lat,
                    "expected_accuracy": exp_acc,
                    "estimate_source": est_src,
                    "reason": reason,
                }
            )

        return PlanResult(
            chosen=chosen_eval.template,
            estimated_cost_usd=c_cost,
            estimated_latency_ms=c_lat,
            expected_accuracy=c_acc,
            rejected_candidates=tuple(rejected),
            budget_exceeded=budget_exceeded,
            budget_warning=budget_warning,
            estimate_source=c_src,
        )
