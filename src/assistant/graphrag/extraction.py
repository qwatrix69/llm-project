"""Извлечение сущностей и связей из чанка. Требование FR-1."""

import json

from assistant.infra.config import vocabulary
from assistant.infra.grounding import CODE_TYPES, canonical_name, find_codes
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
    "Пример: если текст утверждает, что деталь P-1042 заменена на P-1042B, "
    "верни сущности Part:P-1042 и Part:P-1042B и связь "
    "{\"subject_type\":\"Part\",\"subject\":\"P-1042\",\"type\":\"REPLACED_BY\","
    "\"object_type\":\"Part\",\"object\":\"P-1042B\"}."
)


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
        return _build_result(chunk, entities, relations, codes, names)
    return ExtractionResult(chunk.chunk_id, chunk.doc_id)
