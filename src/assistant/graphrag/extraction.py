"""Извлечение сущностей и связей из чанка. Требование FR-1."""

import json
import re

from assistant.infra.config import vocabulary
from assistant.infra.grounding import CODE_TYPES, canonical_name, code_type, find_codes, normalize_code
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import (
    ENTITY_TYPES,
    EXTRACTION_SCHEMA,
    RELATION_SIGNATURES,
    Chunk,
    Entity,
    ExtractionResult,
    Relation,
)

_SIGNATURES = "\n".join(
    f"- {relation_type}: {subject_type} -> {object_type}"
    for relation_type, (subject_type, object_type) in RELATION_SIGNATURES.items()
)
_SYSTEM = (
    "Извлеки из фрагмента документа сущности и прямо утверждаемые связи для графа знаний. "
    "Верни только JSON с массивами entities и relations по заданной схеме. "
    "Не добавляй кодов и фактов из примера, если их нет во фрагменте. "
    "Идентификатор документа в заголовке сам по себе не является фактом: "
    "плановый регламент без кода ошибки не порождает сущностей или связей. "
    f"Допустимые типы сущностей: {', '.join(ENTITY_TYPES)}. "
    "Связи направлены строго так:\n"
    f"{_SIGNATURES}\n"
    "В разделе «Состав узлов» каждая строка вида «узел — деталь, поставщик» даёт три независимые связи: "
    "Model -HAS_PART-> Part (модель из заголовка), Part -IS_A-> Component (название узла) и "
    "Part -SUPPLIED_BY-> Supplier (если поставщик назван). Не пропускай ни одну подтверждённую связь. "
    "Например, заголовок «Руководство AR-900» и строка «В AR-900 установлено: пусковое реле — деталь P-9000, "
    "поставщик ХолодКомплект» означают AR-900 -HAS_PART-> P-9000, P-9000 -IS_A-> пусковое реле и "
    "P-9000 -SUPPLIED_BY-> ХолодКомплект. Название узла не бывает субъектом HAS_PART. "
    "При замене субъект REPLACED_BY — старая деталь, объект — новая; не меняй их местами. "
    "Пример: если текст утверждает, что деталь P-1042 заменена на P-1042B, "
    "верни сущности Part:P-1042 и Part:P-1042B и связь "
    "{\"subject_type\":\"Part\",\"subject\":\"P-1042\",\"type\":\"REPLACED_BY\","
    "\"object_type\":\"Part\",\"object\":\"P-1042B\"}."
)

_MANUAL_ENTRY = re.compile(r"^\s*-\s*(?P<component>.+?)\s+[–—-]\s+деталь\s+(?P<rest>.+)$", re.IGNORECASE)
_REPLACEMENT = re.compile(
    r"деталь\s+(?P<old>\S+)[^.\n]{0,120}снята с производства\.\s*"
    r"Вместо неё устанавливается деталь\s+(?P<new>\S+)",
    re.IGNORECASE,
)


def _raw_relation(subject_type: str, subject: str, kind: str, object_type: str, object_name: str) -> dict:
    return {
        "subject_type": subject_type,
        "subject": subject,
        "type": kind,
        "object_type": object_type,
        "object": object_name,
    }


def _manual_facts(text: str, names: dict[str, list[str]]) -> tuple[list[dict], set[str]]:
    """Возвращает только связи, буквально указанные в строках состава модели."""
    lines = text.splitlines()
    models = [code for code in find_codes(lines[0])] if lines else []
    models = [code for code in models if code_type(code) == "Model"]
    if len(models) != 1:
        return [], set()

    section: list[str] = []
    in_composition = False
    for line in lines[1:]:
        if line.startswith("## "):
            in_composition = line[3:].strip().casefold() == "состав узлов"
        elif in_composition:
            section.append(line)
    model = models[0]
    if model not in find_codes("\n".join(section)):
        return [], set()

    facts: list[dict] = []
    parts: set[str] = set()
    for line in section:
        match = _MANUAL_ENTRY.match(line)
        if match is None:
            continue
        candidates = [code for code in find_codes(match["rest"]) if code_type(code) == "Part"]
        if len(candidates) != 1:
            continue
        part = candidates[0]
        component = canonical_name("Component", match["component"], names)
        if component is None:
            continue
        parts.add(part)
        facts.append(_raw_relation("Model", model, "HAS_PART", "Part", part))
        facts.append(_raw_relation("Part", part, "IS_A", "Component", component))
        supplier_text = re.split(r"\bпоставщик\b", match["rest"], maxsplit=1, flags=re.IGNORECASE)
        if len(supplier_text) == 2:
            supplier = canonical_name("Supplier", supplier_text[1], names)
            if supplier is not None:
                facts.append(_raw_relation("Part", part, "SUPPLIED_BY", "Supplier", supplier))
    return facts, parts


def _replacement_facts(text: str) -> tuple[list[dict], set[frozenset[str]]]:
    """Определяет направление только по явной фразе о снятии и замене детали."""
    facts: list[dict] = []
    pairs: set[frozenset[str]] = set()
    for match in _REPLACEMENT.finditer(text):
        old = normalize_code(match["old"].rstrip(".,;:»"))
        new = normalize_code(match["new"].rstrip(".,;:»"))
        if old is None or new is None or code_type(old) != "Part" or code_type(new) != "Part" or old == new:
            continue
        facts.append(_raw_relation("Part", old, "REPLACED_BY", "Part", new))
        pairs.add(frozenset((old, new)))
    return facts, pairs


def _report_facts(text: str, names: dict[str, list[str]]) -> tuple[list[dict], str | None]:
    """Подтверждает отказ только по явно названным модели и диагностике отчёта."""
    lines = text.splitlines()
    equipment = [line for line in lines if re.match(r"^Оборудование\s*:", line, re.IGNORECASE)]
    diagnosis = [line for line in lines if re.match(r"^Диагностика показала отказ узла\s*:", line, re.IGNORECASE)]
    if len(equipment) != 1 or len(diagnosis) != 1:
        return [], None
    models = [code for code in find_codes(equipment[0]) if code_type(code) == "Model"]
    component_text = diagnosis[0].split(":", 1)[1].split(".", 1)[0]
    component = canonical_name("Component", component_text, names)
    if len(models) != 1 or component is None:
        return [], None
    model = models[0]
    return [_raw_relation("Model", model, "FAILED", "Component", component)], model


def _confirmed_relations(
    text: str, raw_relations: list[dict], codes: set[str], names: dict[str, list[str]]
) -> tuple[list[dict], int]:
    manual, listed_parts = _manual_facts(text, names)
    report, report_model = _report_facts(text, names)
    replacements, replacement_pairs = _replacement_facts(text)
    proposed_pairs: set[frozenset[str]] = set()
    for item in raw_relations:
        if item["type"] != "REPLACED_BY":
            continue
        subject = _checked_entity(item["subject_type"], item["subject"], codes, names)
        object_ = _checked_entity(item["object_type"], item["object"], codes, names)
        if subject is not None and object_ is not None and subject.type == object_.type == "Part":
            pair = frozenset((subject.name, object_.name))
            if pair in replacement_pairs:
                proposed_pairs.add(pair)
    confirmed = manual + report + [
        item for item in replacements if frozenset((item["subject"], item["object"])) in proposed_pairs
    ]
    confirmed_keys = set()
    for item in confirmed:
        subject = _checked_entity(item["subject_type"], item["subject"], codes, names)
        object_ = _checked_entity(item["object_type"], item["object"], codes, names)
        if subject is not None and object_ is not None:
            confirmed_keys.add((subject.node_id, item["type"], object_.node_id))

    kept: list[dict] = []
    dropped = 0
    for item in raw_relations:
        subject = _checked_entity(item["subject_type"], item["subject"], codes, names)
        object_ = _checked_entity(item["object_type"], item["object"], codes, names)
        if subject is None or object_ is None:
            kept.append(item)
            continue
        key = (subject.node_id, item["type"], object_.node_id)
        part = object_.name if item["type"] == "HAS_PART" else subject.name
        protected_manual = item["type"] in {"HAS_PART", "IS_A", "SUPPLIED_BY"} and part in listed_parts
        protected_report = item["type"] == "FAILED" and subject.type == "Model" and subject.name == report_model
        protected_replacement = (
            item["type"] == "REPLACED_BY"
            and subject.type == "Part"
            and object_.type == "Part"
            and frozenset((subject.name, object_.name)) in replacement_pairs
        )
        if (protected_manual or protected_report or protected_replacement) and key not in confirmed_keys:
            dropped += 1
        else:
            kept.append(item)
    return kept + confirmed, dropped


def _parse_response(content: str) -> tuple[list[dict], list[dict]]:
    data = json.loads(content)
    if not isinstance(data, dict):
        raise ValueError("ответ должен быть JSON-объектом")
    entities, relations = data.get("entities"), data.get("relations")
    if not isinstance(entities, list) or not isinstance(relations, list):
        raise ValueError("entities и relations должны быть массивами")
    for item in entities:
        if not isinstance(item, dict) or not all(isinstance(item.get(key), str) for key in ("type", "name")):
            raise ValueError("некорректная запись сущности")
    fields = ("subject_type", "subject", "type", "object_type", "object")
    for item in relations:
        if not isinstance(item, dict) or not all(isinstance(item.get(key), str) for key in fields):
            raise ValueError("некорректная запись связи")
    return entities, relations


def _checked_entity(kind: str, raw_name: str, codes: set[str], names: dict[str, list[str]]) -> Entity | None:
    if kind not in ENTITY_TYPES:
        return None
    name = canonical_name(kind, raw_name, names)
    if name is None or (kind in CODE_TYPES and name not in codes):
        return None
    return Entity(kind, name)


def _build_result(
    chunk: Chunk, raw_entities: list[dict], raw_relations: list[dict], codes: set[str], names: dict[str, list[str]]
) -> ExtractionResult:
    entities: dict[str, Entity] = {}
    relations: dict[tuple[str, str, str], Relation] = {}
    dropped = 0

    for item in raw_entities:
        entity = _checked_entity(item["type"], item["name"], codes, names)
        if entity is None:
            dropped += 1
        else:
            entities[entity.node_id] = entity

    for item in raw_relations:
        subject = _checked_entity(item["subject_type"], item["subject"], codes, names)
        object_ = _checked_entity(item["object_type"], item["object"], codes, names)
        if subject is None or object_ is None:
            dropped += 1
            continue
        relation = Relation(subject, item["type"], object_)
        if not relation.matches_schema():
            dropped += 1
            continue
        entities[subject.node_id] = subject
        entities[object_.node_id] = object_
        relations[(subject.node_id, relation.type, object_.node_id)] = relation

    return ExtractionResult(
        chunk.chunk_id,
        chunk.doc_id,
        [entities[node_id] for node_id in sorted(entities)],
        [relations[key] for key in sorted(relations)],
        dropped,
    )


def extract_chunk(chunk: Chunk, llm: LLMClient) -> ExtractionResult:
    """Возвращает сущности и связи чанка строго по схеме графа.

    Модель вызывается через `llm.chat(..., json_schema=EXTRACTION_SCHEMA)`. Запрос описывает схему
    с направлением каждой связи и содержит хотя бы один пример. Всё, что не подтверждается текстом,
    отбрасывается и считается в `dropped`: код, которого нет в чанке, название не из словаря,
    связь с отброшенным концом. Пригодятся `find_codes` и `canonical_name` из `assistant.infra.grounding`.
    Функция не падает ни на каком ответе модели: одна повторная попытка, затем пустой результат.
    """
    messages = [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": chunk.text}]
    codes, names = set(find_codes(chunk.text)), vocabulary()
    for attempt in range(2):
        response = llm.chat(messages, json_schema=EXTRACTION_SCHEMA, max_tokens=3072)
        try:
            entities, relations = _parse_response(response.content)
        except (TypeError, ValueError):
            if attempt == 0:
                messages.append(
                    {
                        "role": "user",
                        "content": "Предыдущий ответ не соответствовал JSON-схеме. Повтори извлечение "
                        "только для исходного фрагмента и верни JSON с массивами entities и relations.",
                    }
                )
                continue
            return ExtractionResult(chunk.chunk_id, chunk.doc_id)
        relations, dropped = _confirmed_relations(chunk.text, relations, codes, names)
        result = _build_result(chunk, entities, relations, codes, names)
        result.dropped += dropped
        return result
    return ExtractionResult(chunk.chunk_id, chunk.doc_id)
