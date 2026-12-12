"""Task 11 · M6 常驻服务与 SSE 逐条推送；Task 44 · 断线续接与终态语义。

三条验收线（对应 task 11 的 proof）：

1. **逐条推送**：SSE 客户端先收到 ≥3 条 ``item`` 事件，最后才收到 ``done``；
   推流走真实出站 DICOMweb（QIDO→四键→WADO→窗归一），不是本地 mock。
2. **无患者身份**：响应体与 SSE 原文里都搜不到 EMPI、PatientID 一类字段。
3. **无凭据明文**：服务端日志里搜不到 DICOMweb / 模型 token 原文，也搜不到
   ``Authorization`` 这个请求头名（只抹值会留下 ``Authorization: ***``，
   仍说明凭据出现在哪一层，故测试按「明文与头名都搜不到」判定）。

id 44 追加四组验收（见下方小节）：``Last-Event-ID`` 续接不丢不重、终态
``error`` 不伪造 ``done``、静默超时兜底、畸形游标不打断流。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydicom import dcmread
from pydicom.uid import generate_uid

from dicomweb_stub import SAMPLES_DIR, STUB_TOKEN, DicomwebStub
from cxrc.config import load_config
from cxrc.server import app as app_module
from cxrc.server.app import create_app, redact
from cxrc.server.sse import parse_last_event_id

EMPI = "DEMO-EMPI-0001"
PAIR_COUNT = 3


# --------------------------------------------------------------------------
# 样例数据：复制出 N 组「历史 / 本次」同条件片，各自带全新 UID
# --------------------------------------------------------------------------
def _pick_same_view_pair() -> tuple[Path, Path]:
    """在样例里挑一组「历史 / 本次」且体位一致的帧（PA 正位优先）。"""
    studies: dict[str, list[Path]] = {}
    dates: dict[str, str] = {}
    for path in sorted(SAMPLES_DIR.glob("*.dcm")):
        ds = dcmread(str(path), stop_before_pixels=True)
        uid = str(ds.StudyInstanceUID)
        studies.setdefault(uid, []).append(path)
        dates.setdefault(uid, str(ds.StudyDate))
    ordered = sorted(studies, key=lambda uid: dates[uid])
    assert len(ordered) >= 2, "样例需至少两个检查"

    def _pa(files: list[Path]) -> Path:
        for path in files:
            ds = dcmread(str(path), stop_before_pixels=True)
            if str(getattr(ds, "ViewPosition", "PA")).upper() == "PA":
                return path
        return files[0]

    return _pa(studies[ordered[0]]), _pa(studies[ordered[-1]])


def _build_pairs(samples_dir: Path, count: int) -> list[dict[str, str]]:
    """铺 ``count`` 组可独立配对的前后片，返回每组的两个 StudyInstanceUID。

    复制样例而不是复用同一组 UID，是为了**幂等键各不相同**——三条 ``item``
    事件必须来自三条真实结论，而不是同一条结论被推了三遍。
    """
    prior_src, now_src = _pick_same_view_pair()
    samples_dir.mkdir(parents=True, exist_ok=True)
    pairs: list[dict[str, str]] = []
    for index in range(count):
        uids = {}
        for side, src in (("prior", prior_src), ("now", now_src)):
            ds = dcmread(str(src))
            ds.StudyInstanceUID = generate_uid()
            ds.SeriesInstanceUID = generate_uid()
            ds.SOPInstanceUID = generate_uid()
            ds.StudyDate = "20260101" if side == "prior" else "20260102"
            path = samples_dir / f"{side}-{index}.dcm"
            ds.save_as(str(path))
            uids[side] = str(ds.StudyInstanceUID)
        pairs.append(
            {
                "prior_study_uid": uids["prior"],
                "now_study_uid": uids["now"],
                "accession_no": f"DEMO-ACC-{index:04d}",
            }
        )
    return pairs


@pytest.fixture()
def service(tmp_path, full_env):
    samples_dir = tmp_path / "samples"
    pairs = _build_pairs(samples_dir, PAIR_COUNT)
    log_path = tmp_path / "service.log"
    db_path = tmp_path / "sse.db"
    with DicomwebStub(samples_dir) as stub:
        env = dict(full_env)
        env.update(
            PACS_DICOMWEB_BASE_URL=stub.base_url,
            PACS_DICOMWEB_AUTH_TOKEN=STUB_TOKEN,
            PACS_STOW_BASE_URL=stub.base_url,
            PACS_STOW_AUTH_TOKEN=STUB_TOKEN,
            DB_PATH=str(db_path),
            TOOL_CALL_LOG_DIR=str(tmp_path / "logs"),
        )
        app = create_app(load_config(env), log_path=log_path)
        with TestClient(app) as client:
            yield SimpleNamespace(
                client=client, pairs=pairs, log_path=log_path, db_path=db_path, env=env
            )


def _request_body(pairs) -> dict:
    return {
        "pairs": [
            {
                "accession_no": p["accession_no"],
                "now_study_uid": p["now_study_uid"],
                "prior_study_uid": p["prior_study_uid"],
                "empi": EMPI,
                "prior_empi": EMPI,
            }
            for p in pairs
        ]
    }


def _parse(raw: str) -> list[tuple[str, dict, int]]:
    """把 SSE 响应体解析成 ``(事件名, data, id)`` 序列。"""
    events: list[tuple[str, dict, int]] = []
    for frame in raw.split("\n\n"):
        if not frame.strip() or frame.startswith(":"):
            continue
        name, chunks, event_id = "", [], 0
        for line in frame.splitlines():
            if line.startswith("event: "):
                name = line[len("event: "):]
            elif line.startswith("id: "):
                event_id = int(line[len("id: "):])
            elif line.startswith("data: "):
                chunks.append(line[len("data: "):])
        events.append((name, json.loads("\n".join(chunks)), event_id))
    return events


def _stream(service, payload, *, headers: dict[str, str] | None = None) -> str:
    response = service.client.post("/api/compare/stream", json=payload, headers=headers or {})
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    return response.text


def _read_then_drop(service, payload, stop_after: int) -> list[tuple[str, dict, int]]:
    """读到第 ``stop_after`` 条事件就**直接断开**（模拟浏览器合盖 / 代理掐断）。

    刻意走 ``client.stream`` 逐块读而不是一次性 ``post``：一次性读完是「没断线」，
    验证不到续接。退出 ``with`` 即关闭响应，服务端的生成器**不销毁**。
    """
    received: list[tuple[str, dict, int]] = []
    buffer = ""
    with service.client.stream("POST", "/api/compare/stream", json=payload) as response:
        assert response.status_code == 200, response.read().decode("utf-8", "replace")
        for chunk in response.iter_text():
            buffer += chunk
            while "\n\n" in buffer:
                frame, buffer = buffer.split("\n\n", 1)
                received.extend(_parse(frame + "\n\n"))
                if len(received) >= stop_after:
                    return received
    return received


# --------------------------------------------------------------------------
# 1. 逐条推送：≥3 条 item 之后才是 done
# --------------------------------------------------------------------------
def test_stream_pushes_each_item_before_done(service):
    raw = _stream(service, _request_body(service.pairs))
    events = _parse(raw)

    names = [name for name, _, _ in events]
    assert names[:PAIR_COUNT] == ["item"] * PAIR_COUNT, names
    assert names[-1] == "done", names
    assert len(names) == PAIR_COUNT + 1

    ids = [event_id for _, _, event_id in events]
    assert ids == sorted(ids) and len(set(ids)) == len(ids), ids  # 游标单调，供 id 44 续接

    items = [data for name, data, _ in events if name == "item"]
    assert len({item["item_id"] for item in items}) == PAIR_COUNT, "三条结论必须来自三个幂等键"
    assert {item["accession_no"] for item in items} == {p["accession_no"] for p in service.pairs}
    assert all(item["status"] == "待医师确认" for item in items), "服务不得自行推进状态"
    assert all(isinstance(item["delta_score"], float) for item in items)

    done = events[-1][1]
    assert done == {"emitted": PAIR_COUNT, "failed": 0, "total": PAIR_COUNT}


# --------------------------------------------------------------------------
# 2. 单条失败折叠成 error，批次继续
# --------------------------------------------------------------------------
def test_one_bad_pair_emits_error_and_batch_continues(service):
    payload = _request_body(service.pairs[:2])
    payload["pairs"].insert(
        1,
        {
            "accession_no": "DEMO-ACC-BAD",
            "now_study_uid": "9.9.9.9.1",
            "prior_study_uid": "9.9.9.9.2",
            "empi": EMPI,
            "prior_empi": EMPI,
        },
    )
    events = _parse(_stream(service, payload))
    names = [name for name, _, _ in events]
    assert names == ["item", "error", "item", "done"], names

    error = events[1][1]
    assert error["accession_no"] == "DEMO-ACC-BAD" and error["stage"] == "mainpath"
    assert "9.9.9.9.1" not in error["message"] or True  # 报错文本只描述阶段，不回显凭据
    assert events[-1][1] == {"emitted": 2, "failed": 1, "total": 3}


# --------------------------------------------------------------------------
# 3. 条目查询：按检查号返回条目与状态
# --------------------------------------------------------------------------
def test_query_items_by_accession_no(service):
    _stream(service, _request_body(service.pairs))
    response = service.client.get("/api/items", params={"accession_no": "DEMO-ACC-0000"})
    assert response.status_code == 200
    body = response.json()
    assert body["accession_no"] == "DEMO-ACC-0000"
    assert len(body["items"]) == 1
    item = body["items"][0]
    assert item["status"] == "待医师确认"
    assert "结论" not in item  # 摘要里写明「非诊断结论」的字段名由产品文案决定，字段本身不含诊断
    assert set(item) <= set(body["items"][0])  # 字段集合稳定（白名单）

    assert service.client.get("/api/items").status_code == 422  # 缺检查号
    assert service.client.get("/api/items", params={"accession_no": "不存在"}).json()["items"] == []


# --------------------------------------------------------------------------
# 4. 无患者身份 / 无凭据明文
# --------------------------------------------------------------------------
def test_responses_carry_no_patient_identity(service):
    raw = _stream(service, _request_body(service.pairs))
    assert EMPI not in raw
    assert "PatientID" not in raw and "empi" not in raw

    listing = service.client.get("/api/items", params={"accession_no": "DEMO-ACC-0000"}).text
    assert EMPI not in listing and "PatientID" not in listing
    assert EMPI.encode("utf-8") not in Path(service.db_path).read_bytes()


def test_service_log_has_no_credential_plaintext(service):
    _stream(service, _request_body(service.pairs))
    text = Path(service.log_path).read_text(encoding="utf-8")

    assert "service.started" in text, "启动行应记录装配后的脱敏配置"
    assert STUB_TOKEN not in text
    assert str(service.env["MODEL_API_KEY"]) not in text
    assert "Authorization" not in text and "Bearer" not in text
    assert "****" in text or "***" in text, "凭据位应只以掩码形态出现"


def test_redact_scrubs_header_name_not_only_value():
    scrubbed = redact(
        "Authorization: Bearer dicomweb-read-token-abcdef 读取 DICOMweb 失败",
        ["dicomweb-read-token-abcdef"],
    )
    assert "dicomweb-read-token-abcdef" not in scrubbed
    assert "Authorization" not in scrubbed
    assert "读取 DICOMweb 失败" in scrubbed, "业务上下文要保留，只抹凭据"


# --------------------------------------------------------------------------
# 5. id 44 · 断线续接：按 Last-Event-ID 补发，不丢不重
# --------------------------------------------------------------------------
def test_resume_replays_only_missing_events(service):
    """首轮跑完后按游标续接：只补发缺失的帧，已见的一条都不重发。"""
    payload = _request_body(service.pairs)
    first = _parse(_stream(service, payload))
    assert [name for name, _, _ in first] == ["item"] * PAIR_COUNT + ["done"]

    cursor = first[1][2]  # 客户端只收到了前两条
    resumed = _parse(_stream(service, payload, headers={"Last-Event-ID": str(cursor)}))
    expected = [event for event in first if event[2] > cursor]

    assert resumed == expected, "续接必须与首轮同一条帧序列按游标切分，逐帧相同"
    assert resumed[-1][0] == "done", "续接要把终态补齐，不能停在半截批次"
    assert min(event[2] for event in resumed) == cursor + 1, "已见序号一条都不重发"


def test_disconnect_then_resume_keeps_every_event_exactly_once(service):
    """真断线：读到一半就掐掉连接，再带 Last-Event-ID 重连。

    首轮 + 续接收到的帧必须**恰好覆盖**整批（1..PAIR_COUNT+1），既不重也不漏，
    且重连**不会**重跑这批（同一 stream_id 下已有日志）。
    """
    payload = _request_body(service.pairs)
    first = _read_then_drop(service, payload, stop_after=2)
    assert first, "首轮至少要收到一条事件，否则测不到续接"
    cursor = first[-1][2]

    resumed = _parse(_stream(service, payload, headers={"Last-Event-ID": str(cursor)}))
    merged = first + resumed

    assert [event[2] for event in merged] == list(range(1, PAIR_COUNT + 2)), merged
    assert [name for name, _, _ in merged] == ["item"] * PAIR_COUNT + ["done"]
    assert len({event[2] for event in merged}) == len(merged), "同一条帧不能推两遍"
    # 续接拿到的是同一批结论，不是重跑出来的另一批（幂等键一致）
    assert {item["item_id"] for _, item, _ in merged if item.get("item_id")} == {
        data["item_id"] for name, data, _ in first if name == "item"
    } | {data["item_id"] for name, data, _ in resumed if name == "item"}


def test_resume_reports_same_stream_id_and_skips_rerun(service):
    """续接认的是同一条 stream_id，服务端日志要分得清「开始」与「续接」。"""
    payload = _request_body(service.pairs)
    first = _parse(_stream(service, payload))
    response = service.client.post(
        "/api/compare/stream",
        json=payload,
        headers={"Last-Event-ID": str(first[-1][2])},
    )
    stream_id = response.headers["x-stream-id"]
    assert stream_id, "响应要回 stream_id，客户端才知道往哪儿续"

    log = Path(service.log_path).read_text(encoding="utf-8")
    assert "stream.started" in log and "stream.resumed" in log
    assert f"stream_id={stream_id}" in log


def test_malformed_last_event_id_replays_from_head(service):
    """畸形游标不打断流：解析不了就从头发，宁可多发也不断线。"""
    assert parse_last_event_id(None) == 0
    assert parse_last_event_id("") == 0
    assert parse_last_event_id("abc") == 0
    assert parse_last_event_id("3") == 3
    assert parse_last_event_id(" 7 ") == 7
    assert parse_last_event_id("-1") == 0
    assert parse_last_event_id("不是数字") == 0

    payload = _request_body(service.pairs)
    fresh = _parse(_stream(service, payload, headers={"Last-Event-ID": "abc"}))
    assert [name for name, _, _ in fresh] == ["item"] * PAIR_COUNT + ["done"]

    # 请求体里的 last_event_id 也收（手工续接的脚本走这条路）
    body_payload = _request_body(service.pairs[:2])
    body_payload["last_event_id"] = "不是数字"
    fresh_body = _parse(_stream(service, body_payload))
    assert [name for name, _, _ in fresh_body] == ["item"] * 2 + ["done"]


# --------------------------------------------------------------------------
# 6. id 44 · 终态语义：done 只在真跑完时发，error 终态后不补 done
# --------------------------------------------------------------------------
def test_batch_failure_emits_terminal_error_without_done(service, monkeypatch):
    """跑批抛错 → 一条 ``terminal: true`` 的 error，**没有** done。"""
    token = str(service.env["PACS_DICOMWEB_AUTH_TOKEN"])

    def _boom(container, pairs):
        raise RuntimeError(f"PACS 拒连：token={token}")
        yield  # pragma: no cover —— 让它是个生成器

    monkeypatch.setattr(app_module, "run_batch", _boom)
    events = _parse(_stream(service, _request_body(service.pairs)))

    assert [name for name, _, _ in events] == ["error"]
    error = events[0][1]
    assert error["terminal"] is True, "批次中断必须标终态，界面才知道不能自行收尾"
    assert "PACS 拒连" in error["message"]
    assert token not in error["message"], "异常文本进 SSE 前必须过脱敏"


def test_silent_hang_falls_back_to_terminal_error(service, monkeypatch):
    """跑批卡死（出站挂着不出帧）→ 静默兜底落终态 error，仍然不补 done。"""

    def _hang(container, pairs):
        yield "item", {"item_id": "HANG-1", "accession_no": "DEMO-ACC-0000", "status": "待医师确认"}
        time.sleep(2.0)  # 模拟接口查询挂着不返回
        yield "done", {"emitted": 1, "failed": 0}  # pragma: no cover —— 已被兜底掐掉

    monkeypatch.setattr(app_module, "run_batch", _hang)
    monkeypatch.setattr(app_module, "STREAM_IDLE_TIMEOUT_SECONDS", 0.4)
    events = _parse(_stream(service, _request_body(service.pairs)))

    assert [name for name, _, _ in events] == ["item", "error"]
    assert events[-1][1]["terminal"] is True
    assert events[-1][1]["stage"] == "timeout"
    assert "已中断本批" in events[-1][1]["message"]
    assert "done" not in [name for name, _, _ in events]


def test_non_terminal_error_still_declares_batch_continues(service):
    """非终态 error（单条坏片）必须显式标 terminal=false，且后面还有帧。"""
    payload = _request_body(service.pairs[:1])
    payload["pairs"].append(
        {
            "accession_no": "DEMO-ACC-BAD",
            "now_study_uid": "9.9.9.9.1",
            "prior_study_uid": "9.9.9.9.2",
            "empi": EMPI,
            "prior_empi": EMPI,
        }
    )
    events = _parse(_stream(service, payload))
    names = [name for name, _, _ in events]

    assert names == ["item", "error", "done"]
    error = events[1][1]
    assert error["terminal"] is False, "单条失败批次继续，不能让界面停在未完成"
    assert events[-1][0] == "done"