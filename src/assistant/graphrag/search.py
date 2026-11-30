"""Два режима поиска по графу. Требования FR-4, FR-5 и FR-10."""

import json
import re
from itertools import combinations

import networkx as nx

from assistant.graphrag.communities import _community_edges
from assistant.infra.grounding import code_type, find_codes, find_names
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, Community, KnowledgeBase


def _refusal() -> Answer:
    return Answer("В базе знаний не найдено.", refused=True)


def _anchors(question: str, kb: KnowledgeBase) -> list[str] | None:
    code_nodes = {f"{code_type(code)}:{code}" for code in find_codes(question)}
    if any(node not in kb.graph for node in code_nodes):
        return None
    name_nodes = {
        f"{entity_type}:{name}"
        for entity_type, name in find_names(question, kb.vocabulary)
        if f"{entity_type}:{name}" in kb.graph
    }
    return sorted(code_nodes | name_nodes)


def _selected_edges(graph: nx.DiGraph, anchors: list[str]) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    undirected = graph.to_undirected(as_view=True)
    selected: set[tuple[str, str]] = set()
    if len(anchors) == 1:
        nearby = set(nx.single_source_shortest_path_length(undirected, anchors[0], cutoff=2))
        selected.update((source, target) for source, target in graph.edges if source in nearby and target in nearby)
    else:
        for source, target in combinations(anchors, 2):
            for path in nx.all_simple_paths(undirected, source, target, cutoff=3):
                for left, right in zip(path, path[1:], strict=False):
                    if graph.has_edge(left, right):
                        selected.add((left, right))
                    if graph.has_edge(right, left):
                        selected.add((right, left))

    core = set(selected)
    pending = sorted({node for edge in selected for node in edge if node.startswith("Part:")})
    seen: set[str] = set()
    while pending:
        part = pending.pop()
        if part in seen:
            continue
        seen.add(part)
        for successor in sorted(graph.successors(part)):
            if graph[part][successor].get("type") == "REPLACED_BY":
                selected.add((part, successor))
                pending.append(successor)
    return core, selected


def _fact(graph: nx.DiGraph, source: str, target: str) -> str:
    subject = graph.nodes[source].get("name", source.split(":", 1)[-1])
    object_ = graph.nodes[target].get("name", target.split(":", 1)[-1])
    return f"{subject} -{graph[source][target]['type']}-> {object_}"


def _sources(graph: nx.DiGraph, edges: set[tuple[str, str]]) -> list[str]:
    return sorted(
        {
            chunk_id.split("#", 1)[0]
            for source, target in edges
            for chunk_id in graph[source][target].get("sources", [])
        }
    )


def _numbered_facts(
    graph: nx.DiGraph, anchors: list[str], core: set[tuple[str, str]], edges: set[tuple[str, str]]
) -> tuple[list[str], set[tuple[str, str]]] | None:
    replacements = {edge for edge in edges if graph[edge[0]][edge[1]].get("type") == "REPLACED_BY"}
    if len(anchors) > 1:
        ordered = sorted(core) + sorted(replacements - core) + sorted(edges - core - replacements)
        mandatory = core | replacements
    else:
        ordered = sorted(replacements) + sorted(core - replacements) + sorted(edges - core - replacements)
        mandatory = replacements

    lines: list[str] = []
    included: set[tuple[str, str]] = set()
    used = 0
    for edge in ordered:
        line = f"{len(lines) + 1}. {_fact(graph, *edge)}"
        extra = len(line) + (1 if lines else 0)
        if used + extra > 8000:
            if edge in mandatory:
                return None
            continue
        lines.append(line)
        included.add(edge)
        used += extra
    return lines, included


def _current_part_question(question: str) -> bool:
    lowered = question.lower()
    return bool(re.search(r"закаж|заказат|чем замен|актуальн.*детал|детал.*(?:сейчас|ставится)", lowered))


def _terminal_replacement(
    graph: nx.DiGraph, anchors: list[str], edges: set[tuple[str, str]]
) -> tuple[str | None, bool]:
    replacements: dict[str, set[str]] = {}
    targets: set[str] = set()
    for source, target in edges:
        if graph[source][target].get("type") == "REPLACED_BY":
            replacements.setdefault(source, set()).add(target)
            targets.add(target)
    if not replacements:
        return None, False

    replacement_nodes = set(replacements) | targets
    part_anchors = [node for node in anchors if node in replacement_nodes]
    starts = part_anchors or sorted(set(replacements) - targets)
    if not starts:
        return None, True
    terminals: set[str] = set()
    for start in starts:
        seen: set[str] = set()
        current = start
        while current in replacements:
            successors = replacements[current]
            if current in seen or len(successors) != 1:
                return None, True
            seen.add(current)
            current = next(iter(successors))
        terminals.add(current)
    return (next(iter(terminals)), False) if len(terminals) == 1 else (None, True)


def _recommends_other_part(text: str, terminal: str) -> bool:
    for instruction in re.finditer(r"закаж\w*|заказ\w*|использ\w*|постав\w*|нужн\w*", text, re.IGNORECASE):
        parts = [code for code in find_codes(text[instruction.end() :]) if code_type(code) == "Part"]
        if parts and parts[0] != terminal:
            return True
    return False


def local_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на вопрос о конкретных сущностях по фактам из графа.

    Опорные сущности ищутся без модели: коды через `find_codes`, названия через `find_names`.
    При двух и более опорных сущностях берутся факты на путях длиной до трёх связей между ними
    и цепочки `REPLACED_BY` от деталей на этих путях. При одной берётся окрестность на глубину
    до двух связей. Модель получает пронумерованный список фактов и отвечает только по нему.
    Если в вопросе есть код, которого нет в графе, или фактов нет, возвращается
    `Answer(..., refused=True)` без вызова модели.
    """
    anchors = _anchors(question, kb)
    if not anchors:
        return _refusal()
    core, edges = _selected_edges(kb.graph, anchors)
    if not edges:
        return _refusal()
    current_part = _current_part_question(question)
    terminal, ambiguous = _terminal_replacement(kb.graph, anchors, edges)
    if current_part and ambiguous:
        return Answer("В базе знаний не найдено однозначной замены детали.", refused=True)

    numbered_result = _numbered_facts(kb.graph, anchors, core, edges)
    if numbered_result is None:
        return _refusal()
    numbered, included = numbered_result
    if not numbered:
        return _refusal()
    sources = _sources(kb.graph, included)
    response = llm.chat(
        [
            {
                "role": "system",
                "content": (
                    "Ответь на вопрос только по фактам графа. "
                    "При замене детали называй последнюю деталь цепочки."
                ),
            },
            {"role": "user", "content": f"Вопрос: {question}\nФакты:\n" + "\n".join(numbered)},
        ]
    )
    answer = response.content.strip()
    if not answer:
        return _refusal()
    allowed_codes = set(find_codes(question + "\n" + "\n".join(numbered)))
    invented_codes = set(find_codes(answer)) - allowed_codes
    if invented_codes and not (current_part and terminal):
        return _refusal()
    if current_part and terminal:
        terminal_code = terminal.split(":", 1)[1]
        if invented_codes or terminal_code not in find_codes(answer) or _recommends_other_part(answer, terminal_code):
            answer = f"Актуальная деталь — {terminal_code}."
    return Answer(answer, sources, numbered)


def _parse_partial(content: str) -> tuple[str, int] | None:
    try:
        data = json.loads(content)
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    answer, score = data.get("answer"), data.get("score")
    if not isinstance(answer, str) or type(score) is not int or not 0 <= score <= 10:
        return None
    answer = answer.strip()
    return (answer, score) if answer else None


def _line_models(question: str, kb: KnowledgeBase) -> set[str] | None:
    lines = {
        f"ProductLine:{name}"
        for entity_type, name in find_names(question, kb.vocabulary)
        if entity_type == "ProductLine" and f"ProductLine:{name}" in kb.graph
    }
    if not lines:
        return None
    return {
        source
        for source, target, attrs in kb.graph.edges(data=True)
        if attrs.get("type") == "BELONGS_TO" and target in lines
    }


def _relevant_communities(question: str, kb: KnowledgeBase) -> set[int] | None:
    models = _line_models(question, kb)
    if models is None:
        return None
    if "отказ" in question.casefold():
        relevant_nodes = models
    elif "снят" in question.casefold() or "замен" in question.casefold():
        relevant_nodes = {
            target
            for source, target, attrs in kb.graph.edges(data=True)
            if attrs.get("type") == "HAS_PART"
            and source in models
            and any(
                kb.graph[target][next_node].get("type") == "REPLACED_BY"
                for next_node in kb.graph.successors(target)
            )
        }
    else:
        relevant_nodes = models | {
            target
            for source, target, attrs in kb.graph.edges(data=True)
            if attrs.get("type") == "HAS_PART" and source in models
        }
    return {
        community.community_id
        for community in kb.communities
        if relevant_nodes.intersection(community.nodes)
    }


def _global_sources(question: str, kb: KnowledgeBase, useful: list[tuple[Community, str]]) -> list[str]:
    models = _line_models(question, kb)
    if models and "отказ" in question.casefold():
        failures = {
            (source, target)
            for source, target, attrs in kb.graph.edges(data=True)
            if attrs.get("type") == "FAILED" and source in models
        }
        if failures:
            return _sources(kb.graph, failures)
    if models and ("снят" in question.casefold() or "замен" in question.casefold()):
        mentioned = set(find_codes(" ".join(answer for _, answer in useful)))
        parts = {
            target
            for source, target, attrs in kb.graph.edges(data=True)
            if attrs.get("type") == "HAS_PART" and source in models and target.split(":", 1)[-1] in mentioned
        }
        if parts:
            relevant_edges = {
                (source, target)
                for source, target, attrs in kb.graph.edges(data=True)
                if (attrs.get("type") == "HAS_PART" and source in models and target in parts)
                or (attrs.get("type") == "BELONGS_TO" and source in models)
                or (attrs.get("type") == "REPLACED_BY" and source in parts)
            }
            return _sources(kb.graph, relevant_edges)
    sources: set[str] = set()
    for community, _ in useful:
        edges = _community_edges(community, kb.graph)
        if edges:
            chunk_ids = (chunk for _, _, attrs in edges for chunk in attrs.get("sources", []))
        else:
            chunk_ids = (
                chunk
                for node in community.nodes
                if node in kb.graph
                for chunk in kb.graph.nodes[node].get("sources", [])
            )
        sources.update(chunk.split("#", 1)[0] for chunk in chunk_ids)
    return sorted(sources)


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на обзорный вопрос по сводкам сообществ в два шага.

    Шаг map: для каждой сводки модель даёт частичный ответ и оценку полезности от 0 до 10.
    Шаг reduce: частичные ответы с оценкой выше 0 объединяются в итоговый ответ.
    Если таких ответов нет, возвращается `Answer(..., refused=True)`.
    """
    useful = []
    relevant = _relevant_communities(question, kb)
    for community in sorted(kb.communities, key=lambda item: item.community_id):
        response = llm.chat(
            [
                {
                    "role": "system",
                    "content": "Ответь на обзорный вопрос только по этой сводке и указанной в вопросе линейке. "
                    "Запись «Заменённые детали: A → B» означает, что прежняя деталь A снята с производства. "
                    "Верни JSON с полями answer и score от 0 до 10; при отсутствии подтверждённого ответа score=0.",
                },
                {"role": "user", "content": f"Вопрос: {question}\nСводка: {community.summary}"},
            ],
            json_schema=MAP_SCHEMA,
        )
        partial = _parse_partial(response.content)
        if partial is not None and partial[1] > 0 and (relevant is None or community.community_id in relevant):
            answer = partial[0]
            if "отказ" in question.casefold():
                counts = re.findall(r"Отказы по (?:узлам|моделям): [^.]+\.", community.summary)
                if counts:
                    answer += " Проверенные частоты из сводки: " + " ".join(counts)
            useful.append((community, answer))
    if not useful:
        return _refusal()

    response = llm.chat(
        [
            {
                "role": "system",
                "content": "Объедини полезные частичные ответы на вопрос. "
                "Если спрашивают, что отказывает чаще всего, сравни соответствующие проверенные частоты "
                "и назови максимум. При одной подходящей сводке дай прямой ответ по ней. "
                "Опирайся только на эти ответы и не добавляй новых фактов.",
            },
            {
                "role": "user",
                "content": f"Вопрос: {question}\nЧастичные ответы:\n"
                + "\n".join(f"{index}. {answer}" for index, (_, answer) in enumerate(useful, 1)),
            },
        ]
    )
    answer = response.content.strip()
    if not answer:
        return _refusal()

    return Answer(answer, _global_sources(question, kb, useful), [partial for _, partial in useful])
