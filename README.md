# NimbusDesk - ДЗ 3 по MLOps

Агент отвечает по документации NimbusDesk, проверяет сведения об организации и сервисах, хранит память пользователя и создаёт обращения после отдельного подтверждения. Модель возвращает план действий и поток ответа. API связывает каждый шаг с записью в PostgreSQL. Условие приведено в `ASSIGNMENT.md`.

Готовый показ можно посмотреть без учётной записи Imladris. [Видеозапись, 1 мин 35 с](reports/NimbusDesk-demo.mp4) · [Сценарий и временные отметки](reports/DEMO.md).

В итоговом сравнении grounded-v3 подтвердил 18/48 официальных попыток, исходная версия в том же сравнении - 14/48. В первоначальной работе результат был 16/48. Ограничения модели видны и в видео. После записи процессы учебного проекта на Imladris остановлены. [Отчёт и результаты](reports/REPORT.md).

## Запуск из чистого клона

Нужны Git, Python 3 и Docker Compose v2 либо профиль Linux без Docker, описанный ниже. Для настоящих ответов нужен совместимый с OpenAI сервер модели с конечными точками `GET /v1/models` и `POST /v1/chat/completions`, потоковым выводом, структурированным JSON-планом и контекстом от 4096 токенов на слот. Модель в эксперименте - Qwen3-1.7B Q8_0. Обучение не требуется.

```sh
make init
# В .env можно добавить NIMBUS_MODEL_URL, NIMBUS_MODEL, NIMBUS_MODEL_API_KEY.
# По умолчанию контейнер ожидает модель на host.docker.internal:8080/v1.
make up
make health
make seed
make test
docker compose exec -T agent python -m nimbus.client --session first chat 'Каков лимит файла на тарифе Team?'
```

`make init` при первом запуске создаёт `.env` с приватными случайными токенами четырёх тестовых пользователей. Файл остаётся на машине оператора. Векторные представления и текущее состояние домена хранятся в PostgreSQL в разных таблицах. Повторный запуск и загрузка исходных данных сохраняют диалоги и новые обращения. Агент доступен на `http://127.0.0.1:8000`, просмотр трасс на `http://127.0.0.1:8002`. В просмотрщике используется токен выбранной тестовой личности. Через команду `python -m nimbus.client traces` можно исследовать те же данные. Команды `remember`, `delete`, `confirm`, `history`, `trace` описаны в `python -m nimbus.client --help`.

```sh
make eval CONFIG=baseline
make eval CONFIG=candidate
make load CONFIG=baseline CONCURRENCY=1
make load CONFIG=baseline CONCURRENCY=4
make load CONFIG=baseline CONCURRENCY=8
make down
```

`make down` останавливает окружение и сохраняет данные. Явная команда `make clean` удаляет том PostgreSQL **этого учебного проекта**. В Linux-профиле она удаляет каталог его остановленного кластера. Это удаляет диалоги, память и обращения. Сохранённые в `reports/` измерения остаются доступны. На общем сервере оставьте отдельный каталог для этой работы.

## Профиль Linux без доступа к Docker

На x86-64 Linux рабочее дерево расположено в отдельном каталоге `nimbusdesk-hw3/src`. Рядом с `src` установщик создаёт `packages`, `venv` и `run`. Нужны Python 3.14 с venv, bash, curl, unzip, sha256sum и системные библиотеки для бинарного PostgreSQL 16.2. Для модели нужна совместимая сборка llama.cpp с CUDA. В прогоне использована Quadro RTX 4000 8 ГБ, одна карта на модель, восемь слотов по 4096 токенов. Сервисы слушают только loopback, PostgreSQL - приватный Unix-сокет.

```sh
ops/bootstrap-native
curl -fL --retry 3 -o ../packages/qwen.gguf 'https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/resolve/90862c4b9d2787eaed51d12237eafdfe7c5f6077/Qwen3-1.7B-Q8_0.gguf'
(cd ../packages && echo '061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a  qwen.gguf' | sha256sum -c -)
# Укажите разрешённую на стенде карту и путь к установленному llama-server.
CUDA_VISIBLE_DEVICES=3 LLAMA_SERVER="$HOME/glm_like/llama.cpp/build124/bin/llama-server" ops/native model
make RUNMODE=native up
make RUNMODE=native health
ops/native exec python -m nimbus.client --session first chat 'Каков лимит файла на тарифе Team?'
```

На Imladris переходите в `~/nimbusdesk-hw3/src`. Порты агента, доменного API, модели и просмотра трасс - 24531, 24532, 24533 и 24535. Чтобы открыть просмотрщик на своей машине, добавьте к штатной SSH-команде флаг `-L 24535:127.0.0.1:24535` и откройте локальный порт 24535. Для резервного развёртывания можно задать другой `NIMBUS_HOME` и `NIMBUS_PORT_BASE`. Каждому экземпляру нужны отдельные исходники и файл `.env`. Параметры конфигураций приведены в `config/`. Для смены штатной версии на сервере выполните `NIMBUS_CONFIG=candidate ops/native restart-agent`. Для отката замените значение на `baseline`.

## Состав работы

- `reports/REPORT.md` - результаты эксперимента, нагрузка, решение о выпуске и ограничения.
- `reports/QUALITATIVE_AUDIT.md` - разбор 12 конкретных ответов и расхождений с автоматической оценкой.
- `reports/PROTOCOL.md` - гипотеза и критерии, записанные до итоговой оценки.
- `reports/DEMO.md` - сценарий живого показа с командами.
- `reports/TRACE_REVIEW.md` и `reports/evidence/` - разбор запросов, сохранение состояния, проверка повтора и откат.
- `reports/results/` - измерения отдельных попыток и запросов. В учебных данных используются вымышленные организации и учётные записи.
- `reports/STORAGE.md` - представление документов, фильтры, память и HTTP-инструменты.
- `data/cases_extra.jsonl`, `evaluation/` и `tests/` - дополнительные сценарии, оценщик и автоматические проверки.
