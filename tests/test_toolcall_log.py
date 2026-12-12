"""Task 24：工具调用留痕落盘与调用链指纹复算。

验收四条（对应 task.json steps）：

1. 每次工具调用落 ToolCallLog，按幂等键分文件；
2. 指纹由规范化 args + content 算出（排序键、去时间戳、剔过程量）；
3. 可按幂等键回读调用链做复算校验；
4. 同一幂等键两次运行指纹相同，落盘文件条数 = 调用次数。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cxrc.agent.toolcall_log import (
    IdentityLeakError,
    ReplayCheck,
    ToolCallLedger,
    ToolCallLog,
    canonicalize_content,
    canonicalize_value,
    ledger_filename,
    load_chain,
    replay_check,
    utcnow,
)

KEY = "1.2.840.113619.2.55.3.1234.5678.9|1.2.840.10008.5.1.4.1.1.2.3|chain-v1"


def entry(call_id: str, name: str, *, args=None, content: str = "{}", **kw) -> ToolCallLog:
    return ToolCallLog(
        timestamp=utcnow(),
        tool_call_id=call_id,
        name=name,
        args=args if args is not None else {"series_uid": "1.2.3.4"},
        content=content,
        **kw,
    )


def make_run(tmp_path: Path) -> tuple[ToolCallLedger, Path]:
    """跑一次「三工具调用链」并落盘，返回台账与文件路径。"""
    ledger = ToolCallLedger(KEY)
    ledger.record(entry("call-1", "fetch_prior", content=json.dumps({"count": 2})))
    ledger.record(entry("call-2", "compare_window", args={"width": 1200, "height": 900}))
    ledger.record(entry("call-3", "judge_delta", content=json.dumps({"delta": 0.31})))
    return ledger, ledger.save(tmp_path)


# ---------------------------------------------------------------- step 1 落盘


def test_每次调用落一条留痕且按幂等键分文件(tmp_path: Path) -> None:
    ledger, path = make_run(tmp_path)

    assert path.name == ledger_filename(KEY)
    assert path.name.startswith("tool_calls_") and path.name.endswith(".json")
    assert path.parent == tmp_path
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["idempotency_key"] == KEY
    # 落盘文件里的留痕条数 = 工具调用次数
    assert len(payload["tool_calls"]) == len(ledger) == 3
    assert [item["name"] for item in payload["tool_calls"]] == [
        "fetch_prior",
        "compare_window",
        "judge_delta",
    ]
    # 每条都带齐参考产品 ToolCallLog 的五个字段
    for item in payload["tool_calls"]:
        assert set(item) >= {"timestamp", "tool_call_id", "name", "args", "content"}


def test_同一幂等键重跑覆盖同一份留痕文件(tmp_path: Path) -> None:
    _, first = make_run(tmp_path)
    _, second = make_run(tmp_path)

    assert first == second
    assert len(list(tmp_path.glob("tool_calls_*.json"))) == 1


def test_不同幂等键落到不同文件(tmp_path: Path) -> None:
    a = ToolCallLedger("key-a")
    a.record(entry("c1", "fetch_prior"))
    b = ToolCallLedger("key-b")
    b.record(entry("c1", "fetch_prior"))

    path_a, path_b = a.save(tmp_path), b.save(tmp_path)
    assert path_a != path_b
    assert {p.name for p in tmp_path.glob("tool_calls_*.json")} == {path_a.name, path_b.name}


# ------------------------------------------------------------ step 2 指纹规范化


def test_同一幂等键两次运行指纹相同(tmp_path: Path) -> None:
    first, _ = make_run(tmp_path)
    second, _ = make_run(tmp_path)

    assert first.fingerprint() == second.fingerprint()
    assert len(first.fingerprint()) == 16


def test_时间戳与耗时抖动不影响指纹() -> None:
    a = ToolCallLedger(KEY)
    a.record(entry("call-1", "fetch_prior", content=json.dumps({"count": 2}), duration_ms=12.5))

    b = ToolCallLedger(KEY)
    b.record(
        ToolCallLog(
            timestamp="1999-01-01T00:00:00.000+08:00",  # 墙钟完全不同
            tool_call_id="call-1",
            name="fetch_prior",
            args={"series_uid": "1.2.3.4"},
            content=json.dumps({"count": 2, "saved_at": "2026-10-13T09:00:00+08:00"}),
            status="ok",
            duration_ms=980.25,  # 耗时完全不同
        )
    )

    assert a.fingerprint() == b.fingerprint()


def test_args_键序不同不影响指纹() -> None:
    a = ToolCallLedger(KEY)
    a.record(entry("call-1", "compare_window", args={"width": 1200, "height": 900}))
    b = ToolCallLedger(KEY)
    b.record(entry("call-1", "compare_window", args={"height": 900, "width": 1200}))

    assert a.fingerprint() == b.fingerprint()


def test_测量值变化必须改指纹() -> None:
    a = ToolCallLedger(KEY)
    a.record(entry("call-1", "judge_delta", content=json.dumps({"delta": 0.31})))
    b = ToolCallLedger(KEY)
    b.record(entry("call-1", "judge_delta", content=json.dumps({"delta": 0.62})))

    assert a.fingerprint() != b.fingerprint()


def test_工具乱序不影响指纹() -> None:
    a, b = ToolCallLedger(KEY), ToolCallLedger(KEY)
    a.record(entry("call-1", "fetch_prior"))
    a.record(entry("call-2", "judge_delta"))
    b.record(entry("call-2", "judge_delta"))
    b.record(entry("call-1", "fetch_prior"))

    assert a.fingerprint() == b.fingerprint()


def test_规范化剔过程量保留测量值() -> None:
    normalized = canonicalize_value(
        {"height": 900, "width": 1200, "duration_ms": 88.1, "started_at": "2026-10-13T08:00:00"}
    )
    assert normalized == {"height": 900, "width": 1200}

    text = canonicalize_content('{"saved_at": "2026-10-13T08:00:00+08:00", "area_mm2": 1234.5}')
    assert json.loads(text) == {"area_mm2": 1234.5}

    assert canonicalize_content("完成于 2026-10-13T08:00:00+08:00，耗时 88ms") == (
        "完成于 <TS>，耗时 88ms"
    )


def test_幂等键不同指纹不同() -> None:
    a, b = ToolCallLedger("key-a"), ToolCallLedger("key-b")
    a.record(entry("call-1", "fetch_prior"))
    b.record(entry("call-1", "fetch_prior"))

    assert a.fingerprint() != b.fingerprint()


# -------------------------------------------------------- step 3 回读复算校验


def test_按幂等键回读调用链并复算(tmp_path: Path) -> None:
    ledger, _ = make_run(tmp_path)

    reloaded = load_chain(tmp_path, KEY)
    assert reloaded is not None
    assert reloaded.idempotency_key == KEY
    assert len(reloaded) == 3
    assert reloaded.names() == ("fetch_prior", "compare_window", "judge_delta")
    assert reloaded.fingerprint() == ledger.fingerprint()


def test_回读不存在的幂等键返回空(tmp_path: Path) -> None:
    assert load_chain(tmp_path, "不存在") is None
    check = replay_check(tmp_path, "不存在")
    assert isinstance(check, ReplayCheck)
    assert check.found is False
    assert check.summary()["entry_count"] == 0


def test_复算校验通过且与本次指纹一致(tmp_path: Path) -> None:
    ledger, _ = make_run(tmp_path)

    check = replay_check(tmp_path, KEY, ledger.fingerprint())
    assert check.found is True
    assert check.self_consistent is True
    assert check.matches is True
    assert check.compare(ledger.fingerprint()) is True
    assert check.entry_count == len(ledger) == 3
    assert check.names == ("fetch_prior", "compare_window", "judge_delta")
    assert check.summary()["recorded_fingerprint"] == ledger.fingerprint()


def test_留痕被改过则复算校验失败(tmp_path: Path) -> None:
    _, path = make_run(tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["tool_calls"][2]["content"] = json.dumps({"delta": 0.99})  # 篡改判定结果
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    check = replay_check(tmp_path, KEY)
    assert check.self_consistent is False
    assert check.compare(check.recorded_fingerprint) is False


# ------------------------------------------------------------- 脱敏与身份闸


def test_凭据在落盘前被脱敏(tmp_path: Path) -> None:
    ledger = ToolCallLedger(KEY, secrets=("s3cr3t-token",))
    ledger.record(
        entry(
            "call-1",
            "fetch_prior",
            args={"url": "https://pacs.example/wado?token=s3cr3t-token"},
            content='{"error": "上游 401，Authorization: Bearer s3cr3t-token"}',
        )
    )
    path = ledger.save(tmp_path)
    raw = path.read_text(encoding="utf-8")

    assert "s3cr3t-token" not in raw
    assert "已脱敏" in raw


def test_身份明文被拦截不落盘(tmp_path: Path) -> None:
    ledger = ToolCallLedger(KEY)
    with pytest.raises(IdentityLeakError):
        ledger.record(entry("call-1", "fetch_prior", args={"patient_id": "P001"}))
    with pytest.raises(IdentityLeakError):
        ledger.record(entry("call-2", "fetch_prior", content="命中 DEMO-EMPI-0001"))