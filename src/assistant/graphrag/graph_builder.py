"""Сборка графа знаний из результатов извлечения. Требование FR-2."""

import networkx as nx

from assistant.infra.schemas import Entity, ExtractionResult


def build_graph(results: list[ExtractionResult]) -> nx.DiGraph:
    """Объединяет результаты по всем чанкам в один направленный граф.

    Узел: идентификатор `Entity.node_id`, атрибуты `type`, `name`, `sources` (список chunk_id).
    Ребро: атрибуты `type`, `weight` (число разных чанков, где связь найдена), `sources`.
    Связи, не соответствующие схеме (`Relation.matches_schema`), отбрасываются. Если между двумя
    деталями есть `REPLACED_BY` в обе стороны, остаётся связь с большим весом, при равенстве
    отбрасываются обе. Число таких конфликтов записывается в `graph.graph["conflicts"]`.
    """
    nodes: dict[str, tuple[Entity, set[str]]] = {}
    edges: dict[tuple[str, str, str], set[str]] = {}

    for result in results:
        for entity in result.entities:
            nodes.setdefault(entity.node_id, (entity, set()))[1].add(result.chunk_id)
        for relation in result.relations:
            if not relation.matches_schema():
                continue
            for entity in (relation.subject, relation.object):
                nodes.setdefault(entity.node_id, (entity, set()))[1].add(result.chunk_id)
            key = (relation.subject.node_id, relation.type, relation.object.node_id)
            edges.setdefault(key, set()).add(result.chunk_id)

    discarded_edges: set[tuple[str, str, str]] = set()
    conflicts = 0
    for (subject, relation_type, object_), sources in sorted(edges.items()):
        if relation_type != "REPLACED_BY" or subject >= object_:
            continue
        reverse = (object_, relation_type, subject)
        if reverse not in edges:
            continue
        conflicts += 1
        reverse_sources = edges[reverse]
        if len(sources) <= len(reverse_sources):
            discarded_edges.add((subject, relation_type, object_))
        if len(reverse_sources) <= len(sources):
            discarded_edges.add(reverse)

    graph = nx.DiGraph(conflicts=conflicts)
    for node_id in sorted(nodes):
        entity, sources = nodes[node_id]
        graph.add_node(node_id, type=entity.type, name=entity.name, sources=sorted(sources))
    for (subject, relation_type, object_), sources in sorted(edges.items()):
        if (subject, relation_type, object_) in discarded_edges:
            continue
        graph.add_edge(subject, object_, type=relation_type, weight=len(sources), sources=sorted(sources))
    return graph
