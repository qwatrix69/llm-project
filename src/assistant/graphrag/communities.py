"""Сообщества графа и их сводки. Требование FR-3."""

from collections import Counter

import networkx as nx

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community


def _community_edges(community: Community, graph: nx.DiGraph) -> list[tuple[str, str, dict]]:
    """Факты сводки, включая граничные отказы и принадлежность модели линейке."""
    members = set(community.nodes)
    edges = [
        (source, target, attrs)
        for source, target, attrs in graph.edges(data=True)
        if (source in members and target in members)
        or (attrs.get("type") in {"FAILED", "REPLACED_BY"} and source in members)
        or (attrs.get("type") == "BELONGS_TO" and (source in members or target in members))
    ]
    return sorted(edges, key=lambda edge: (edge[0], edge[1], edge[2].get("type", "")))


def _node_name(graph: nx.DiGraph, node: str) -> str:
    return graph.nodes[node].get("name", node.split(":", 1)[-1])


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Разбивает узлы на сообщества алгоритмом Лувена с фиксированным `seed`.

    Каждый узел входит ровно в одно сообщество. Поле `summary` здесь остаётся пустым.
    """
    if not graph:
        return []

    undirected = nx.Graph()
    undirected.add_nodes_from(sorted(graph.nodes))
    for source, target, attrs in sorted(graph.edges(data=True), key=lambda edge: (edge[0], edge[1])):
        weight = attrs.get("weight", 1)
        if undirected.has_edge(source, target):
            undirected[source][target]["weight"] += weight
        else:
            undirected.add_edge(source, target, weight=weight)

    groups = nx.community.louvain_communities(undirected, weight="weight", seed=7)
    members = sorted(sorted(group) for group in groups)
    return [Community(community_id, nodes) for community_id, nodes in enumerate(members)]


def summarize_community(community: Community, graph: nx.DiGraph, llm: LLMClient) -> str:
    """Сводка сообщества не длиннее 150 слов: какие сущности входят, как связаны, что встречается чаще.

    Все числа считает код по весам рёбер и передаёт модели готовыми. Модель их только формулирует.
    """
    edges = _community_edges(community, graph)
    failures_by_component: Counter[str] = Counter()
    failures_by_model: Counter[str] = Counter()
    replacements: list[tuple[str, str]] = []
    facts = []
    for source, target, attrs in edges:
        relation_type = attrs.get("type", "")
        weight = attrs.get("weight", 1)
        facts.append(f"{_node_name(graph, source)} -{relation_type}-> {_node_name(graph, target)} (вес {weight})")
        if relation_type == "FAILED":
            failures_by_model[_node_name(graph, source)] += weight
            failures_by_component[_node_name(graph, target)] += weight
        elif relation_type == "REPLACED_BY":
            replacements.append((source, target))

    lines = ["Сущности: " + ", ".join(sorted(community.nodes)), "Факты:", *facts]
    for title, counts in (("Отказы по узлам", failures_by_component), ("Отказы по моделям", failures_by_model)):
        lines.append(title + ": " + ", ".join(f"{name} — {counts[name]}" for name in sorted(counts)))
    response = llm.chat(
        [
            {
                "role": "system",
                "content": "Напиши по-русски сводку сообщества до 150 слов по переданным фактам. "
                "Используй только готовые числа и не добавляй новых сущностей или фактов.",
            },
            {"role": "user", "content": "\n".join(lines)},
        ],
        max_tokens=512,
    )
    words = response.content.split()
    if not words:
        words = ("Сущности: " + ", ".join(sorted(community.nodes)) if community.nodes else "Сущностей нет.").split()
    verified = []
    if failures_by_component:
        verified.append(
            "Отказы по узлам: "
            + ", ".join(f"{name} — {failures_by_component[name]}" for name in sorted(failures_by_component))
            + "."
        )
        verified.append(
            "Отказы по моделям: "
            + ", ".join(f"{name} — {failures_by_model[name]}" for name in sorted(failures_by_model))
            + "."
        )
    if replacements:
        replacement_facts = []
        for source, target in replacements:
            lines = {
                _node_name(graph, line)
                for model in graph.predecessors(source)
                if graph[model][source].get("type") == "HAS_PART"
                for line in graph.successors(model)
                if graph[model][line].get("type") == "BELONGS_TO"
            }
            lineage = f" (линейка {', '.join(sorted(lines))})" if lines else ""
            replacement_facts.append(f"{_node_name(graph, source)} → {_node_name(graph, target)}{lineage}")
        verified.append("Заменённые детали: " + ", ".join(replacement_facts) + ".")
    return " ".join((" ".join(verified).split() + words)[:150])
