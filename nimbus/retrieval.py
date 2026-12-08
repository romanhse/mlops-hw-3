"""Small offline Russian/English retrieval model. No network or process-random hash."""

from collections import Counter
import hashlib
import math
import re
from functools import lru_cache

INDEX_FORMAT = "lexical-concepts-384-v1"
DIMENSIONS = 384
STOP = set("а без бы в во вы где да для до его если есть же за и из или им их к как какой какая какие какие-то ли мне мы на наш не него но о об он она от по под при с со так это я".split())
SUFFIX = re.compile(r"(иями|ями|ами|ого|его|ему|ому|ыми|ими|иях|ах|ях|ов|ев|ей|ую|юю|ом|ем|ой|ая|яя|ое|ее|ие|ые|ый|ий|ть|а|я|е|и|ы|о|у|ю|ь)$")
# Stable, versioned domain vocabulary, shared by document, query and memory encoding.
CONCEPTS = {
    "upload": ("загруз", "выгрузить файл на сервер", "upload"),
    "file": ("файл", "file"),
    "limit": ("лимит", "максимальн", "ограничен", "предел"),
    "quota": ("хранилищ", "квот", "занят", "свободн"),
    "trash": ("корзин", "удален", "удалён", "retention"),
    "history": ("верси", "истори"),
    "sharing": ("ссылк", "link"),
    "operator": ("оператор", "эскалац", "очеред"),
    "subscription": ("тариф", "подписк", "plan"),
    "authentication": ("вход", "авторизац", "аутентификац", "saml", "sso", "auth"),
    "billing": ("оплат", "возврат", "деньг", "платеж"),
    "incident": ("авари", "сбой", "недоступ", "инцидент", "outage", "degraded"),
    "priority": ("приоритет", "срочност", "p1", "p2", "p3"),
    "ticket": ("обращен", "тикет", "заявк", "ticket"),
    "export": ("экспорт", "выгрузк", "export"),
    "os": ("ос", "os", "операцион", "client_os", "linux", "macos", "windows"),
    "style": ("инструкц", "формат", "стиль", "answer_style", "предпочита"),
    "diagnostics": ("диагност", "диагноз"),
}


def terms(text):
    words = re.findall(r"[a-zа-я0-9]+(?:[-_][a-zа-я0-9]+)*", text.lower().replace("ё", "е"))
    result = []
    for word in words:
        if word in STOP:
            continue
        result.append(SUFFIX.sub("", word) if len(word) > 4 else word)
        for concept, roots in CONCEPTS.items():
            if any(word == root or (len(root) > 2 and word.startswith(root)) for root in roots):
                result.append("@" + concept)
    return result


@lru_cache(maxsize=16384)
def bucket(token):
    digest = hashlib.blake2s(token.encode(), digest_size=4).digest()
    n = int.from_bytes(digest, "little")
    return n % DIMENSIONS, (-1 if n & (1 << 31) else 1)


def embedding(text):
    features = Counter()
    for term in terms(text):
        features[term] += 1.5 if term.startswith("@") else 1.0
        if not term.startswith("@") and len(term) >= 4:
            for i in range(len(term) - 2):
                features["~" + term[i:i + 3]] += 0.15
    vector = [0.0] * DIMENSIONS
    for token, count in features.items():
        i, sign = bucket(token)
        vector[i] += sign * math.log1p(count)
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


def cosine(a, b):
    # Both vectors are normalized before persistence.
    return sum(x * y for x, y in zip(a, b))


def rank(rows, query, weight):
    query_vector = embedding(query)
    query_terms = set(terms(query))
    documents = [terms(row["title"] + " " + row["text"]) for row in rows] if weight else []
    document_frequency = Counter(term for doc in documents for term in set(doc))
    average_length = sum(map(len, documents)) / max(1, len(documents)) or 1.0
    for i, row in enumerate(rows):
        # pgvector returns the same cosine from SQL; the real[] fallback computes it here.
        similarity = row.pop("similarity") if "similarity" in row else cosine(row.pop("embedding"), query_vector)
        lexical = 0.0
        if weight:
            counts = Counter(documents[i])
            for term in query_terms.intersection(counts):
                freq = counts[term]
                idf = math.log1p((len(rows) - document_frequency[term] + .5) / (document_frequency[term] + .5))
                denom = freq + 1.2 * (.25 + .75 * len(documents[i]) / average_length)
                lexical += idf * freq * 2.2 / denom
        row["score"] = (1 - weight) * similarity + weight * lexical / (lexical + 4)
    return sorted(rows, key=lambda row: (-row["score"], row["chunk_id"]))


def chunks(text, size=640, overlap=80):
    """Character offsets always point back to the original document text."""
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            split = text.rfind(" ", start + size // 2, end)
            if split != -1:
                end = split
        yield start, end, text[start:end]
        if end == len(text):
            break
        start = end - min(overlap, end - start - 1)
