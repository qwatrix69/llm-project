"""Цикл агента. Требования FR-7, FR-8, FR-9 и FR-10."""

import json
import re
from collections.abc import Callable

from assistant.agent.tools import TOOL_SCHEMAS, WAREHOUSES
from assistant.infra.erp_client import ErpNotFound, ErpRejected, ErpUnavailable
from assistant.infra.grounding import code_type, find_codes, normalize_code
from assistant.infra.llm import LLMClient, tool_message
from assistant.infra.schemas import AgentResult, ToolStep


def _part_codes(text: str) -> set[str]:
    return {code for code in find_codes(text) if code_type(code) == "Part"}


def _observed_parts(tool: str, result: dict) -> set[str]:
    if tool in ("search_knowledge", "summarize_topic"):
        facts = result.get("facts", [])
        content = str(result.get("answer", "")) + "\n" + "\n".join(fact for fact in facts if isinstance(fact, str))
        return _part_codes(content)
    return _part_codes(str(result.get("part_id", "")))


def _observed_replacements(result: dict) -> dict[str, set[str]]:
    replacements: dict[str, set[str]] = {}
    for fact in result.get("facts", []):
        if not isinstance(fact, str) or "-REPLACED_BY->" not in fact:
            continue
        left, right = fact.split("-REPLACED_BY->", 1)
        sources, targets = sorted(_part_codes(left)), sorted(_part_codes(right))
        if len(sources) == len(targets) == 1:
            replacements.setdefault(sources[0], set()).add(targets[0])
    return replacements


def _latest_part(part: str, replacements: dict[str, set[str]]) -> tuple[str | None, bool]:
    current = part
    seen: set[str] = set()
    while current in replacements:
        targets = replacements[current]
        if current in seen or len(targets) != 1:
            return None, True
        seen.add(current)
        current = next(iter(targets))
    return current, bool(seen)


_CODE_FRAGMENT = re.compile(r"(?<!\w)[A-Za-zА-Яа-яЁё]{1,2}[- ]?\d{2,4}[A-Za-zА-Яа-яЁё]?(?!\w)")
_QUANTITY_UNIT = re.compile(r"(?:шт\b\.?|штук(?:и|у)?\b|единиц(?:а|ы)?\b)", re.IGNORECASE)
_ORDER_VERB = re.compile(r"(?:закаж\w*|заказ\w*|оформ\w*)\s*(?:заказ)?\s*[:,-]?\s*$", re.IGNORECASE)
_ORDER_INTENT = re.compile(r"\b(?:закаж\w*|заказ\w*|оформ\w*)\b", re.IGNORECASE)
_ORDER_ACTION = re.compile(r"^\s*(?:оформ\w*|созда\w*\s+заказ|закаж\w*)\b", re.IGNORECASE)
_STOCK_INTENT = re.compile(r"\b(?:есть ли|остат\w*|налич\w*|на складе|проверь)\b", re.IGNORECASE)
_NUMBER = r"(?<![\w-])(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?![\w-])"
_PRICE = re.compile(rf"({_NUMBER})\s*(?:руб(?:\.|ля|лей|ль)?|₽)(?!\w)", re.IGNORECASE)
_STOCK = re.compile(rf"({_NUMBER})\s*(?:шт\.?|штук(?:и|у)?|единиц(?:а|ы)?)(?!\w)", re.IGNORECASE)
_PRICE_LABEL = re.compile(rf"\b(?:цена|стоимость|стоит)(?:\s*[:=–-]\s*|\s+)({_NUMBER})", re.IGNORECASE)
_STOCK_LABEL = re.compile(rf"\b(?:остаток|наличие|в наличии|осталось)(?:\s*[:=–-]\s*|\s+)({_NUMBER})", re.IGNORECASE)
_ORDER_ID = re.compile(r"(?<!\w)SO-\d+(?!\w)", re.IGNORECASE)
_ORDER_CREATED = re.compile(
    r"\b(?:заказ(?:\s+SO-\d+)?\s+(?:успешно\s+)?(?:создан|оформлен|размещ[её]н)|"
    r"(?:создан|оформлен|размещ[её]н)\s+заказ|"
    r"(?:создал[аи]?|оформил[аи]?)\s+заказ|"
    r"order(?:\s+SO-\d+)?\s+(?:was\s+)?created)\b",
    re.IGNORECASE,
)
_WAREHOUSE_NAMES = {
    "Москва": re.compile(r"\bмоскв(?:а|е|у|ы|ой|ою)\b", re.IGNORECASE),
    "Санкт-Петербург": re.compile(r"\bсанкт[-\s]+петербург(?:е|а|у|ом)?\b", re.IGNORECASE),
    "Казань": re.compile(r"\bказан(?:ь|и|ью)\b", re.IGNORECASE),
    "Новосибирск": re.compile(r"\bновосибирск(?:е|а|у|ом)?\b", re.IGNORECASE),
}
_TOOL_ARGUMENTS = {
    schema["function"]["name"]: set(schema["function"]["parameters"]["required"]) for schema in TOOL_SCHEMAS
}


def _mentioned_warehouses(question: str) -> set[str]:
    return {name for name, pattern in _WAREHOUSE_NAMES.items() if name in WAREHOUSES and pattern.search(question)}


def _asked_quantities(question: str) -> set[int]:
    characters = list(question)
    for match in _CODE_FRAGMENT.finditer(question):
        if normalize_code(match.group()):
            characters[match.start() : match.end()] = " " * len(match.group())
    without_codes = "".join(characters)
    quantities = set()
    for match in re.finditer(r"(?<!\w)\d+(?!\w)", without_codes):
        before = without_codes[max(0, match.start() - 35) : match.start()]
        after = without_codes[match.end() :].lstrip()
        if re.match(r"(?:руб\b|₽)", after, re.IGNORECASE):
            continue
        prefix = without_codes[: match.start()]
        orders = list(_ORDER_INTENT.finditer(prefix))
        if not orders or match.start() - orders[-1].start() > 90:
            continue
        stock_mentions = list(_STOCK_INTENT.finditer(prefix))
        if stock_mentions and stock_mentions[-1].start() > orders[-1].start():
            continue
        if _QUANTITY_UNIT.match(after) or _ORDER_VERB.search(before):
            value = int(match.group())
            if value > 0:
                quantities.add(value)
    return quantities


def _pending_order(
    question: str, allowed_parts: set[str], replacements: dict[str, set[str]]
) -> dict | None:
    quantities = _asked_quantities(question)
    models = {code for code in find_codes(question) if code_type(code) == "Model"}
    warehouses = _mentioned_warehouses(question)
    if len(quantities) != 1 or len(models) != 1 or len(warehouses) != 1 or not allowed_parts:
        return None
    current_parts = set()
    for part in allowed_parts:
        latest, ambiguous = _latest_part(part, replacements)
        if ambiguous or latest is None:
            return None
        current_parts.add(latest)
    if len(current_parts) != 1:
        return None
    return {
        "tool": "create_service_order",
        "args": {
            "part_id": next(iter(current_parts)),
            "warehouse": next(iter(warehouses)),
            "qty": next(iter(quantities)),
            "model": next(iter(models)),
        },
    }


def _pending_answer(arguments: dict) -> str:
    return (
        f"Нужно подтверждение заказа детали {arguments['part_id']}: "
        f"{arguments['qty']} шт., склад {arguments['warehouse']}, модель {arguments['model']}."
    )


def _verified_facts(question: str, steps: list[ToolStep]) -> tuple[set[str], set[int], set[int], set[str]]:
    codes = set(find_codes(question))
    prices: set[int] = set()
    stocks: set[int] = set()
    orders: set[str] = set()
    for step in steps:
        result = step.result
        if not result or step.error or result.get("refused"):
            continue
        codes.update(find_codes(json.dumps(result, ensure_ascii=False)))
        if step.tool == "get_price" and type(result.get("price_rub")) is int:
            prices.add(result["price_rub"])
        if step.tool in ("check_stock", "create_service_order") and type(result.get("qty")) is int:
            stocks.add(result["qty"])
        if step.tool == "create_service_order" and isinstance(result.get("order_id"), str):
            orders.add(result["order_id"].upper())
    return codes, prices, stocks, orders


def _successful_order(steps: list[ToolStep]) -> ToolStep | None:
    for step in steps:
        if step.tool != "create_service_order" or not step.result or step.error:
            continue
        order_id = step.result.get("order_id")
        if isinstance(order_id, str) and _ORDER_ID.fullmatch(order_id):
            return step
    return None


def _successful_order_answer(step: ToolStep) -> str:
    order_id = step.result["order_id"]
    arguments = step.args
    return (
        f"Заказ {order_id} создан: деталь {arguments['part_id']}, {arguments['qty']} шт., "
        f"модель {arguments['model']}, склад {arguments['warehouse']}."
    )


def _unsupported_facts(answer: str, facts: tuple[set[str], set[int], set[int], set[str]]) -> list[str]:
    codes, prices, stocks, orders = facts
    unsupported = [code for code in find_codes(answer) if code not in codes]
    for pattern, observed in ((_PRICE, prices), (_PRICE_LABEL, prices), (_STOCK, stocks), (_STOCK_LABEL, stocks)):
        for match in pattern.finditer(answer):
            value = int(re.sub(r"\D", "", match.group(1)))
            if value not in observed:
                unsupported.append(match.group())
    unsupported.extend(order for order in _ORDER_ID.findall(answer) if order.upper() not in orders)
    if not orders and _ORDER_CREATED.search(answer):
        unsupported.append("утверждение о создании заказа")
    return unsupported


def _limit_answer(question: str, steps: list[ToolStep]) -> str:
    """Сообщает о прерывании вместе с уже полученными результатами инструментов."""
    observations: list[str] = []
    verified = _verified_facts(question, steps)
    for step in steps:
        if step.error:
            if step.error == "Данные ERP получить не удалось.":
                observations.append(step.error)
            continue
        result = step.result
        if not result or result.get("refused"):
            continue
        if step.tool in {"search_knowledge", "summarize_topic"}:
            answer = result.get("answer")
            if isinstance(answer, str) and answer.strip() and not _unsupported_facts(answer, verified):
                observations.append(answer.strip())
        elif step.tool == "check_stock" and type(result.get("qty")) is int:
            observations.append(
                f"Остаток {step.args['part_id']} на складе {step.args['warehouse']}: {result['qty']} шт."
            )
        elif step.tool == "get_price" and type(result.get("price_rub")) is int:
            observations.append(f"Цена {step.args['part_id']}: {result['price_rub']} руб.")
    interruption = "Работа прервана: достигнут лимит вызовов инструментов."
    return interruption + (" Удалось узнать: " + " ".join(dict.fromkeys(observations)) if observations else "")


def run_agent(
    question: str,
    llm: LLMClient,
    tools: dict[str, Callable[..., dict]],
    *,
    max_steps: int = 6,
    confirm: bool = False,
) -> AgentResult:
    """Ведёт диалог с моделью в цикле «рассуждение, вызов инструмента, наблюдение».

    Модель получает `TOOL_SCHEMAS` через `llm.chat(..., tools=...)`. Каждый вызов записывается
    в `steps` как `ToolStep`. Агент сам проверяет номер детали в аргументах (он должен встречаться
    в вопросе или в результатах прошлых инструментов), количество в заказе (должно быть названо
    пользователем) и повторные вызовы. При `ErpUnavailable` вызов повторяется до двух раз.
    Заказ создаётся только при `confirm=True`, иначе агент возвращает `needs_confirmation=True`
    и `pending_action`. Перед выдачей ответа коды, цены и остатки сверяются с вопросом
    и результатами инструментов.
    """
    messages = [
        {
            "role": "system",
            "content": "Отвечай только по вопросу и результатам инструментов. "
            "Если деталь не названа в вопросе, сначала вызови search_knowledge. "
            "Для нового заказа пройди по наблюдённой цепочке REPLACED_BY до последней детали "
            "и только затем проверяй её остаток и цену. Если пользователь просит оформить заказ, "
            "обязательно вызови create_service_order с указанными им количеством, складом и моделью "
            "до финального ответа. Без результата инструмента нельзя утверждать, что заказ создан. "
            "Не придумывай коды деталей, цены и остатки. Заказ требует подтверждения человеком.",
        },
        {"role": "user", "content": question},
    ]
    steps: list[ToolStep] = []
    sources: set[str] = set()
    allowed_parts = _part_codes(question)
    replacements: dict[str, set[str]] = {}
    observations: dict[tuple[str, str], dict] = {}

    while len(steps) < max_steps:
        response = llm.chat(messages, tools=TOOL_SCHEMAS)
        messages.append(response.as_message())
        if not response.tool_calls:
            answer = response.content.strip()
            created_order = _successful_order(steps)
            if created_order is not None:
                return AgentResult(_successful_order_answer(created_order), steps, sorted(sources))
            refused_search = any(
                step.tool in ("search_knowledge", "summarize_topic")
                and step.result
                and step.result.get("refused")
                for step in steps
            )
            has_evidence = any(
                step.result and not step.result.get("error") and not step.result.get("refused") for step in steps
            )
            erp_unavailable = any(step.error == "Данные ERP получить не удалось." for step in steps)
            erp_not_found = any(step.error and step.error.startswith("Данных ERP нет:") for step in steps)
            if refused_search and not has_evidence:
                answer = "В базе знаний не найдено."
                if erp_unavailable:
                    answer += " Данные ERP получить не удалось."
                return AgentResult(answer, steps, sorted(sources), refused=True)
            if erp_not_found and not has_evidence:
                return AgentResult("В базе знаний не найдено. Данных ERP нет.", steps, sorted(sources), refused=True)
            if not confirm and _ORDER_INTENT.search(question) and not any(
                step.tool == "create_service_order" for step in steps
            ):
                pending = _pending_order(question, allowed_parts, replacements)
                if pending:
                    steps.append(ToolStep("create_service_order", pending["args"], error="Ожидает подтверждения."))
                    return AgentResult(
                        _pending_answer(pending["args"]),
                        steps,
                        sorted(sources),
                        needs_confirmation=True,
                        pending_action=pending,
                    )
            if not steps:
                if _ORDER_ACTION.search(question):
                    if len(_asked_quantities(question)) != 1:
                        return AgentResult("Уточните, сколько штук нужно заказать.")
                    models = {code for code in find_codes(question) if code_type(code) == "Model"}
                    if len(models) != 1 or len(_mentioned_warehouses(question)) != 1:
                        return AgentResult("Уточните модель и склад заказа.")
                return AgentResult("В базе знаний не найдено.", refused=True)
            if erp_unavailable and "ERP" not in answer:
                answer = f"{answer} Данные ERP получить не удалось.".strip()
            facts = _verified_facts(question, steps)
            unsupported = _unsupported_facts(answer, facts)
            if unsupported:
                codes, prices, stocks, orders = facts
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Исправь ответ: неподтверждённые факты {unsupported}. "
                            f"Допустимые коды: {sorted(codes)}; цены ERP: {sorted(prices)} руб.; "
                            f"остатки ERP: {sorted(stocks)} шт.; номера заказов ERP: {sorted(orders)}. "
                            "Используй только подтверждённые данные. Если их недостаточно, "
                            "ответь: В базе знаний не найдено."
                        ),
                    }
                )
                correction = llm.chat(messages)
                answer = correction.content.strip()
                if correction.tool_calls or not answer or _unsupported_facts(answer, facts):
                    return AgentResult("В базе знаний не найдено.", steps, sorted(sources), refused=True)
            return AgentResult(
                answer or "В базе знаний не найдено.",
                steps,
                sorted(sources),
                refused=not bool(answer) or answer == "В базе знаний не найдено.",
            )

        for call in response.tool_calls:
            if len(steps) >= max_steps:
                break
            arguments = dict(call.arguments) if isinstance(call.arguments, dict) else {}
            error = None
            if not isinstance(call.arguments, dict) or "_raw" in arguments:
                error = "Аргументы инструмента не являются корректным объектом."
            elif call.name not in tools or call.name not in _TOOL_ARGUMENTS:
                error = "Неизвестный инструмент."
            elif set(arguments) != _TOOL_ARGUMENTS[call.name]:
                error = "Неверные аргументы инструмента."
            elif call.name in ("check_stock", "get_price", "create_service_order"):
                raw_part = arguments.get("part_id")
                part = normalize_code(raw_part) if isinstance(raw_part, str) else None
                if part is None or code_type(part) != "Part" or part not in allowed_parts:
                    error = "Номер детали не подтверждён. Сначала вызовите search_knowledge."
                else:
                    arguments["part_id"] = part
                    if _ORDER_INTENT.search(question):
                        latest, replaced = _latest_part(part, replacements)
                        if replaced:
                            error = (
                                f"Деталь {part} заменена на {latest}; используйте актуальную деталь."
                                if latest
                                else f"Для детали {part} замена не определена однозначно."
                            )
                    raw_model = arguments.get("model")
                    model = normalize_code(raw_model) if isinstance(raw_model, str) else None
                    if model and code_type(model) == "Model":
                        arguments["model"] = model
            if error is not None:
                steps.append(ToolStep(call.name, arguments, error=error))
                messages.append(tool_message(call, {"error": error}))
                continue
            if call.name == "create_service_order":
                qty = arguments.get("qty")
                raw_model = arguments.get("model")
                model = normalize_code(raw_model) if isinstance(raw_model, str) else None
                asked_models = {code for code in find_codes(question) if code_type(code) == "Model"}
                asked_warehouses = _mentioned_warehouses(question)
                if type(qty) is not int or _asked_quantities(question) != {qty}:
                    error = "Уточните, сколько штук нужно заказать."
                elif model is None or code_type(model) != "Model" or arguments.get("warehouse") not in WAREHOUSES:
                    error = "Неверная модель или склад заказа."
                elif asked_models != {model} or asked_warehouses != {arguments["warehouse"]}:
                    error = "Уточните модель и склад заказа: они должны совпадать с вопросом."
                elif any(
                    step.tool == "create_service_order" and step.result and not step.error for step in steps
                ):
                    error = "Заказ уже создан; повторное создание не разрешено."
                if error is not None:
                    steps.append(ToolStep(call.name, arguments, error=error))
                    messages.append(tool_message(call, {"error": error}))
                    continue
                arguments["model"] = model
                if not confirm:
                    steps.append(ToolStep(call.name, arguments, error="Ожидает подтверждения."))
                    return AgentResult(
                        _pending_answer(arguments),
                        steps,
                        sorted(sources),
                        needs_confirmation=True,
                        pending_action={"tool": call.name, "args": arguments},
                    )
            key = (call.name, json.dumps(arguments, ensure_ascii=False, sort_keys=True))
            if key in observations:
                result = observations[key]
            else:
                try:
                    attempts = 3 if call.name in ("check_stock", "get_price", "create_service_order") else 1
                    for attempt in range(attempts):
                        try:
                            result = tools[call.name](**arguments)
                        except ErpUnavailable:
                            if attempt + 1 == attempts:
                                result = {"error": "Данные ERP получить не удалось."}
                            else:
                                continue
                        except ErpNotFound as exc:
                            result = {"error": f"Данных ERP нет: {exc}"}
                        except ErpRejected as exc:
                            result = {"error": f"ERP отклонила запрос: {exc}"}
                        break
                except TypeError:
                    error = "Неверные аргументы инструмента."
                    steps.append(ToolStep(call.name, arguments, error=error))
                    messages.append(tool_message(call, {"error": error}))
                    continue
                observations[key] = result
            steps.append(ToolStep(call.name, arguments, result, result.get("error")))
            if not result.get("error") and not result.get("refused"):
                allowed_parts.update(_observed_parts(call.name, result))
                if call.name == "search_knowledge":
                    for old, successors in _observed_replacements(result).items():
                        replacements.setdefault(old, set()).update(successors)
            if (
                call.name in ("search_knowledge", "summarize_topic")
                and not result.get("refused")
                and not result.get("error")
            ):
                sources.update(result.get("sources", []))
            messages.append(tool_message(call, result))

    created_order = _successful_order(steps)
    if created_order is not None:
        return AgentResult(_successful_order_answer(created_order), steps, sorted(sources))
    return AgentResult(_limit_answer(question, steps), steps, sorted(sources))
