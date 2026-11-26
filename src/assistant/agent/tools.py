"""Инструменты агента. Требование FR-6."""

from collections.abc import Callable

from assistant.graphrag.search import global_search, local_search
from assistant.infra.erp_client import ErpClient, ErpNotFound, ErpRejected
from assistant.infra.grounding import code_type, normalize_code
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import KnowledgeBase

WAREHOUSES = ["Москва", "Санкт-Петербург", "Казань", "Новосибирск"]


def _schema(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


_PART = {"type": "string", "pattern": r"^P-[0-9]{4}[A-Z]?$", "description": "Код детали, например P-1042B"}
_MODEL = {"type": "string", "pattern": r"^(AR|BZ|GS)-[0-9]{3}$", "description": "Код модели, например AR-210"}
_WAREHOUSE = {"type": "string", "enum": WAREHOUSES}
_QUESTION = {"type": "string", "description": "Вопрос пользователя"}

TOOL_SCHEMAS: list[dict] = [
    _schema("search_knowledge", "Найти конкретные факты в графе знаний", {"question": _QUESTION}, ["question"]),
    _schema(
        "summarize_topic", "Ответить на обзорный вопрос по сводкам сообществ", {"question": _QUESTION}, ["question"]
    ),
    _schema(
        "check_stock", "Узнать остаток детали на складе", {"part_id": _PART, "warehouse": _WAREHOUSE},
        ["part_id", "warehouse"],
    ),
    _schema("get_price", "Узнать цену детали", {"part_id": _PART}, ["part_id"]),
    _schema(
        "create_service_order",
        "Создать заказ только после подтверждения человеком",
        {"part_id": _PART, "warehouse": _WAREHOUSE, "qty": {"type": "integer", "minimum": 1}, "model": _MODEL},
        ["part_id", "warehouse", "qty", "model"],
    ),
]


def _typed_code(value: object, expected_type: str) -> str | None:
    if not isinstance(value, str):
        return None
    code = normalize_code(value)
    return code if code and code_type(code) == expected_type else None


def _erp_result(action: Callable[[], dict]) -> dict:
    try:
        return action()
    except ErpNotFound as exc:
        return {"error": f"Данных ERP нет: {exc}"}
    except ErpRejected as exc:
        return {"error": f"ERP отклонила запрос: {exc}"}


def build_tools(kb: KnowledgeBase, llm: LLMClient, erp: ErpClient) -> dict[str, Callable[..., dict]]:
    """Словарь «имя инструмента -> функция». Каждая функция возвращает словарь.

    Функция проверяет свои аргументы до обращения к ERP: склад из списка, номер детали вида P-1042
    или P-1042B, количество больше нуля. При ошибке возвращает {"error": "..."} и ничего не выполняет.
    `ErpNotFound` и `ErpRejected` превращаются в {"error": "..."} с разным текстом, чтобы исходы
    оставались различимыми. `ErpUnavailable` передаётся дальше: повторы делает агент (FR-8).
    """
    def search_knowledge(question: str) -> dict:
        answer = local_search(question, kb, llm)
        return {"answer": answer.text, "facts": answer.facts, "sources": answer.sources, "refused": answer.refused}

    def summarize_topic(question: str) -> dict:
        answer = global_search(question, kb, llm)
        return {"answer": answer.text, "sources": answer.sources, "refused": answer.refused}

    def check_stock(part_id: object = None, warehouse: object = None, **extra: object) -> dict:
        part = _typed_code(part_id, "Part")
        if extra or part is None or warehouse not in WAREHOUSES:
            return {"error": "Неверный номер детали или склад."}
        return _erp_result(lambda: erp.get_stock(part, warehouse))

    def get_price(part_id: object = None, **extra: object) -> dict:
        part = _typed_code(part_id, "Part")
        if extra or part is None:
            return {"error": "Неверный номер детали."}
        return _erp_result(lambda: erp.get_price(part))

    def create_service_order(
        part_id: object = None,
        warehouse: object = None,
        qty: object = None,
        model: object = None,
        **extra: object,
    ) -> dict:
        part = _typed_code(part_id, "Part")
        model_code = _typed_code(model, "Model")
        if (
            extra
            or part is None
            or model_code is None
            or warehouse not in WAREHOUSES
            or type(qty) is not int
            or qty <= 0
        ):
            return {"error": "Неверные аргументы заказа."}
        return _erp_result(lambda: erp.create_order(part, warehouse, qty, model_code))

    return {
        "search_knowledge": search_knowledge,
        "summarize_topic": summarize_topic,
        "check_stock": check_stock,
        "get_price": get_price,
        "create_service_order": create_service_order,
    }
