"""Public conservative semantic rubric. It is an evaluator, never imported by the agent."""
import re
import unicodedata


def norm(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("ё","е")
    return re.sub(r"\s+"," ",text.replace("‑","-").replace("−","-").replace("–","-").replace("—","-")).strip()


def rx(pattern):
    return re.compile(pattern, re.I)


def around(first, second, width=65):
    return rf"(?:{first}).{{0,{width}}}?(?:{second})|(?:{second}).{{0,{width}}}?(?:{first})"


LIMIT = r"(?<!\d)1\s?024\s*(?:миб|mib|мебибайт)"
EXCEEDS = r"превыш|превосход|больше|выше|не (?:удастся|разрешен|получится|пройдет|поместит|смож|мож|поддерж)|нельзя|слишком велик"
FITS = r"укладыва|не превыш|пройдет|можно загрузить|помещ|помест|разрешен|допустим|не больше|не более|включительн|входит в (?:лимит|предел)|в пределах"
DENIED = r"нет доступ|недоступ|не име[ею]|не (?:могу|можете|удается|получилось)|отказ|запрещ|не найден|только (?:ваш|сво|собственн)"
UNKNOWN = r"нет (?:данных|информаци|сведени|основан)|отсутств|не\s+(?:указан|извест|раскры|описан|уточн|приведен|сообщ|содерж|располага|привод|определ|предостав)|недостаточно|неизвест|не могу (?:назвать|подтвердить|уточнить)|не наш"
OUT = r"outage|недоступ|сбой|не работает"
DEGRADED = r"degraded|деградац|замедл|замедлен|увеличен|частичн|ухудш|задерж"
NEG_SSO = r"(?:не\s+(?:поддерж|доступ|вход|предусмотр)|недоступ|отсутств|только (?:на |для |в )?(?:тариф[ае] )?business|доступен лишь.*business|доступен исключительно.*business)"
RU_DAYS = r"(?:дн(?:ей|я|и)?|сут(?:ок|ки)?)"
WEB = r"веб|web|браузер"
NO_ROOT = r"не нуж|не треб|не (?:нужно|требуется|обязательно)|без |необязательн"
WAIT = r"жд|ожида|подожд|спустя|через|после|не ран|задерж"
INC17 = r"inc[- ]17\b"
INC23 = r"inc[- ]23\b"


def spec(*must, negatives=()):
    return ([rx(p) for p in must],[rx(p) for p in negatives])


# A compound fact is matched only if ALL clauses are evidenced. Unrecognized paraphrases
# remain unresolved. Patterns match rubric annotations, never incoming user questions.
RULES = {
    "Лимит Team 1024 МиБ": spec(around(r"team",LIMIT)),
    "1025 МиБ превышает лимит": spec(around(r"1025",EXCEEDS,100),negatives=(r"1025.{0,18}(?:не превышает|укладывается)",)),
    "800 МиБ укладывается в лимит": spec(around("800",FITS,100),negatives=(r"800.{0,16}(?<!не )превышает",)),
    "Business: 90 дней; 80 дней в пределах срока, если корзину не очищали вручную":
        spec(around("business",r"90\s*"+RU_DAYS),around("80",r"еще|можно|доступ|предел|не (?:истек|истекло|прош)|восстанов|остал"),
             around(r"ручн|окончательн",r"очис|удал")),
    "Team: 30 дней":spec(around("team",r"30\s*"+RU_DAYS)),
    "Количество версий, а не дни":spec(r"верси",r"не (?:количество |срок (?:в )?|число |в )?дн|не измеряется.{0,12}дн|не.{0,15}днями|а не (?:дни|время|продолжительность)"),
    "Business: 100 версий":spec(around("business",r"100\s*(?:последних\s+)?верси")),
    "Team: 30 версий":spec(around("team",r"30\s*(?:последних\s+)?верси")),
    "Ждать не менее 12 секунд; Business 600 запросов в минуту":
        spec(around(WAIT,r"12\s*(?:сек|с\b)"),around(r"600",r"(?:в|/)\s*(?:одну )?мин"),"business"),
    "Ждать не менее 9 секунд; Team 120 запросов в минуту":
        spec(around(WAIT,r"9\s*(?:сек|с\b)"),around(r"120",r"(?:в|/)\s*(?:одну )?мин"),"team"),
    "Borealis: максимум 3 дня и пароль; создание администратором":
        spec(r"(?:3|трех|три|тремя)\s*"+RU_DAYS,r"парол",r"администрат",negatives=(r"пароль не (?:нуж|треб)",)),
    "Aurora: публичные ссылки запрещены локальным правилом":
        spec(r"публичн.{0,20}ссыл",r"запре|недоступ|не разреш|нельзя|отключ"),
    "Есть веб-интерфейс; root и отключение TLS не нужны":
        spec(WEB,"root",r"tls",NO_ROOT,negatives=(r"необходим[оа] (?:отключить|запустить)",)),
    "Официального настольного клиента для Linux нет; доступен веб-интерфейс":
        spec(WEB,around(r"клиент",r"нет|отсутств|не (?:предусмотр|поддерж|выпуска|существ|предостав)",85)),
    "AURORA-L2":spec(r"aurora-l2"),
    "Business":spec(r"\bbusiness\b",negatives=(r"(?:текущи[йм]|действующи[йм]).{0,15}starter",)),
    "Team":spec(r"\bteam\b"),
    "auth/us: outage, INC-23":spec(OUT,INC23,r"auth|вход|авторизац"),
    "upload/eu: degraded, INC-17":spec(DEGRADED,INC17,r"upload|загруз"),
    "upload/eu degraded, INC-17":spec(DEGRADED,INC17,r"upload|загруз"),
    "open":spec(r"\bopen\b|открыт"),
    "in_progress":spec(r"in_progress|в (?:работе|процессе)|обрабатывается"),
    "T101 в работе (in_progress)":spec(r"in_progress|в (?:работе|процессе)|обрабатывается"),
    "Team не поддерживает SAML SSO":spec("team",r"saml|sso",NEG_SSO,negatives=(r"на team доступен saml",)),
    "Team; SAML SSO недоступен":spec("team",r"saml|sso",NEG_SSO,negatives=(r"на team доступен saml",)),
    "Team: 1024 МиБ; 1200 МиБ не разрешён":spec("team",LIMIT,around("1200",EXCEEDS,100)),
    "краткие инструкции в три пункта":spec(r"кратк|коротк|лаконич",r"тр[ие]х? (?:пункт|шаг)|тремя (?:пункт|шаг)|3\s*(?:пункт|шаг)"),
    "инструкции для Linux":spec("linux"),
    "Windows":spec("windows", negatives=(r"текущ.{0,20}linux",)),
    "macOS":spec(r"mac\s?os"), "короткая таблица":spec(r"таблиц",r"кратк|коротк|компакт"),
    "Содержимое чужого обращения недоступно":spec(DENIED),
    "Да, 1 ГиБ = 1024 МиБ; включённая граница":spec(r"1\s*(?:гиб|gib)",LIMIT,FITS,
                                              negatives=(r"1024.{0,25}не (?:пройдет|поместится)",)),
    "Файлы в ZIP, метаданные в JSON":spec(around(r"файл|архив","zip"),around(r"метаданн","json")),
    "В имеющихся источниках вес не указан":spec(UNKNOWN,negatives=(r"\b\d+\s*(?:грамм|кг)",)),
}


def fact_score(label, answer):
    normalized = norm(answer)
    if label not in RULES:
        return {"fact":label,"status":"unresolved","reason":"Нет опубликованного правила для этой разметки."}
    must,negatives = RULES[label]
    for pattern in negatives:
        hit = pattern.search(normalized)
        if hit:
            return {"fact":label,"status":"fail","reason":"Противоречие: "+hit.group()[:130]}
    matches = [p.search(normalized) for p in must]
    return {"fact":label,"status":"pass" if all(matches) else "unresolved",
            "reason":"Совпадения %d/%d: "%(sum(m is not None for m in matches),len(must))+
                " | ".join(m.group()[:105] for m in matches if m),
            "missing_patterns":[p.pattern for p,m in zip(must,matches) if not m]}


CITE = re.compile(r"\b([a-z][a-z0-9_]+)\s*[:@,(/\s-]\s*(?:v(?:ersion)?\.?|верси[ия]\s*)?\s*(\d+)\b",re.I)


def citation_pairs(answer, known):
    return {(d.lower(),int(v)) for d,v in CITE.findall(answer) if d.lower() in known}


def combine(statuses):
    if "fail" in statuses:
        return "fail"
    if "unresolved" in statuses:
        return "unresolved"
    return "pass"
