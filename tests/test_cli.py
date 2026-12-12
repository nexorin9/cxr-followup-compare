"""M6 CLI 运维通道（task 46）：healthcheck / recompute / dry-run。

任务书那两条验收各有对应用例：

1. **dry-run 后出站写调用计数 == 0**——PACS STOW 与 EMR 随访两个替身都**起在真实
   地址**上（``PACS_STOW_BASE_URL`` / ``EMR_FOLLOWUP_DOC_BASE_URL`` 都指向它们），
   断言看的是**服务端收到的次数**（``stub.received``），不是客户端自报。
   替身没起、或断言的是客户端计数，这条用例就白写了。
2. **recompute 结果与在线一致**——先按在线主路径跑一遍拿到指纹，再让 CLI 复算，
   指纹必须逐字相同。

另外两条纪律也在这里守住：凭据**没有命令行参数位**，输出摘要里不含凭据原文与
患者身份。

跑法：``pytest tests/test_cli.py -q``。
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from pydicom import dcmread

from cxrc import cli
from cxrc.agent.graph import CompareGraph, make_mainpath_pair
from cxrc.agent.toolcall_log import ledger_filename
from cxrc.agent.tools import ToolRegistry
from cxrc.compare.delta import (
    STATUS_PENDING_CONFIRMATION,
    VERDICT_CLEAR,
    VERDICT_CLEAR_REGRESSION,
    VERDICT_INDETERMINATE,
    VERDICT_NO_CHANGE,
    VERDICT_SLIGHT,
    VERDICT_SLIGHT_REGRESSION,
)
from cxrc.config import load_config
from cxrc.matching.identity import EntityHandle
from cxrc.state.db import ItemStore

from dicomweb_stub import SAMPLES_DIR, STUB_TOKEN as PACS_STUB_TOKEN, DicomwebStub
from emr_followup_stub import STUB_TOKEN as EMR_STUB_TOKEN, EmrFollowupStub

EMPI = "DEMO-EMPI-0001"
ACCESSION_NOW = "DEMO-ACC-NOW"
IDEMPOTENCY_KEY = "DEMO-IDEMPOTENCY-KEY-0001"

#: 在线那一遍登记的替身工具名。自由入参（无契约），只为让留痕里有条目可复算。
STUB_TOOL_NAME = "stub_tool"

ALL_VERDICTS = {
    VERDICT_CLEAR,
    VERDICT_SLIGHT,
    VERDICT_NO_CHANGE,
    VERDICT_SLIGHT_REGRESSION,
    VERDICT_CLEAR_REGRESSION,
    VERDICT_INDETERMINATE,
}


def _sample_studies() -> tuple[str, str]:
    """按日期认出样例里「本次」「历史」两次检查的 StudyInstanceUID。"""
    studies: dict[str, set[str]] = {}
    for path in sorted(SAMPLES_DIR.glob("*.dcm")):
        ds = dcmread(str(path), stop_before_pixels=True)
        studies.setdefault(str(ds.StudyInstanceUID), set()).add(str(ds.StudyDate))
    ordered = sorted(studies, key=lambda uid: min(studies[uid]))
    assert len(ordered) == 2, f"样例应含两次检查，实际 {len(ordered)} 次"
    return ordered[1], ordered[0]  # (now, prior)


@pytest.fixture(autouse=True)
def _reset_active_secrets():
    """CLI 用模块级凭据清单做脱敏；逐例清空，别让上一例的 token 漏到下一例。"""
    original = cli._ACTIVE_SECRETS
    cli._ACTIVE_SECRETS = ()
    yield
    cli._ACTIVE_SECRETS = original


@pytest.fixture()
def stubs():
    """影像与随访两个出站面都起替身——**包括写面**，否则「零写调用」无从证伪。"""
    with DicomwebStub() as dicom, EmrFollowupStub() as emr:
        yield dicom, emr


def _wire(
    monkeypatch: pytest.MonkeyPatch,
    full_env: dict[str, str],
    dicom: DicomwebStub,
    emr: EmrFollowupStub,
    *,
    db_path: str,
    log_dir: str,
) -> None:
    """把整张环境变量表写进 ``os.environ``。

    CLI 走 :func:`probe_startup` → :func:`load_config`，读的是**进程环境**而不是
    传入的 dict，所以这里必须 ``setenv``，不能只构造一个 dict 传给 config。
    四个出站面（含两个**写**面）全部指向替身：dry-run 若真发了 POST，
    替身会记下来，断言就会红。
    """
    env = dict(full_env)
    env.update(
        {
            "PACS_DICOMWEB_BASE_URL": dicom.base_url,
            "PACS_DICOMWEB_AUTH_TOKEN": PACS_STUB_TOKEN,
            "PACS_STOW_BASE_URL": dicom.base_url,
            "PACS_STOW_AUTH_TOKEN": PACS_STUB_TOKEN,
            "EMR_FOLLOWUP_DOC_BASE_URL": emr.base_url,
            "EMR_FOLLOWUP_DOC_TOKEN": EMR_STUB_TOKEN,
            "DB_PATH": db_path,
            "TOOL_CALL_LOG_DIR": log_dir,
        }
    )
    for key, value in env.items():
        monkeypatch.setenv(key, value)


def _run(argv: list[str]) -> tuple[int, str]:
    out = io.StringIO()
    code = cli.main(argv, stdout=out, stderr=io.StringIO())
    return code, out.getvalue()


def _run_json(argv: list[str]) -> tuple[int, dict, str]:
    code, text = _run(argv)
    return code, json.loads(text), text


def _dry_run_argv(now: str, prior: str, *, db_path: str = "", log_dir: str = "") -> list[str]:
    argv = [
        "dry-run",
        "--accession-no", ACCESSION_NOW,
        "--now-study-uid", now,
        "--prior-study-uid", prior,
        "--empi", EMPI,
    ]
    if db_path:
        argv += ["--db-path", db_path]
    if log_dir:
        argv += ["--log-dir", log_dir]
    return argv


def _stub_tool_factory(calls: dict[str, int]):
    """造一个纯回显的工具工厂。

    在线那一遍**必须带至少一个已登记工具**：留痕的每一条目对应一次工具调用，
    工具表为空时留痕是空的，于是「复算指纹与在线一致」退化成比两个空串、
    「改一条留痕看能不能发现」也无从谈起——那两条用例就都不成立。
    """

    def impl(**kwargs):
        calls["invocations"] += 1
        return {"tool": STUB_TOOL_NAME, "args": sorted(kwargs)}

    return lambda: impl


def _online_fingerprint(full_env, dicom: DicomwebStub, emr: EmrFollowupStub,
                        db_path: str, log_dir: str) -> str:
    """按在线主路径跑一遍，返回落盘留痕的调用链指纹。"""
    config = load_config(
        {
            **full_env,
            "PACS_DICOMWEB_BASE_URL": dicom.base_url,
            "PACS_DICOMWEB_AUTH_TOKEN": PACS_STUB_TOKEN,
            "PACS_STOW_BASE_URL": dicom.base_url,
            "PACS_STOW_AUTH_TOKEN": PACS_STUB_TOKEN,
            "EMR_FOLLOWUP_DOC_BASE_URL": emr.base_url,
            "EMR_FOLLOWUP_DOC_TOKEN": EMR_STUB_TOKEN,
            "DB_PATH": db_path,
            "TOOL_CALL_LOG_DIR": log_dir,
        }
    )
    registry = ToolRegistry()
    registry.register(STUB_TOOL_NAME, _stub_tool_factory({"invocations": 0}))
    now, prior = _sample_studies()
    run = CompareGraph(pair=make_mainpath_pair(config)).run(
        {
            "handle": EntityHandle(EMPI),
            "prior_handle": EntityHandle(EMPI),
            "accession_no": ACCESSION_NOW,
            "now_study_uid": now,
            "prior_study_uid": prior,
        },
        registry,
        idempotency_key=IDEMPOTENCY_KEY,
        log_dir=log_dir,
    )
    assert run.item is not None
    # 留痕非空是这批用例的前提，先在这里拦住，别让失败落到「断言 entry_count>0」
    # 那种看不出根因的地方。
    assert len(run.ledger) > 0, "留痕里应有至少一条工具调用"
    return run.ledger.fingerprint()


# ---------------------------------------------------------------- 退出码与命令面
def test_exit_codes_are_distinct_and_documented():
    assert set(cli.EXIT_CODES) == {0, 2, 3, 4, 5, 6}
    assert len(set(cli.EXIT_CODES.values())) == len(cli.EXIT_CODES)
    assert cli.EXIT_OK == 0 and cli.EXIT_USAGE == 2 and cli.EXIT_NOT_READY == 3


def test_three_subcommands_are_registered():
    parser = cli.build_parser()
    assert parser.parse_args(["healthcheck"]).command == "healthcheck"
    assert parser.parse_args(["recompute", "--idempotency-key", "k"]).command == "recompute"
    assert (
        parser.parse_args(
            [
                "dry-run",
                "--accession-no", ACCESSION_NOW,
                "--now-study-uid", "1",
                "--prior-study-uid", "2",
                "--empi", EMPI,
            ]
        ).command
        == "dry-run"
    )


def test_no_credential_argument_slot():
    """凭据只从环境变量读：命令线上**没有** --token / --api-key 这类位置。"""
    for flag in ("--token", "--api-key", "--auth-token", "--password", "--model-api-key"):
        with pytest.raises(SystemExit) as excinfo:
            cli.main(["healthcheck", flag, "x"], stdout=io.StringIO(), stderr=io.StringIO())
        assert excinfo.value.code == cli.EXIT_USAGE


# ---------------------------------------------------------------- healthcheck
def test_healthcheck_ready(clean_env, full_env, monkeypatch, tmp_path, stubs):
    dicom, emr = stubs
    _wire(monkeypatch, full_env, dicom, emr,
          db_path=str(tmp_path / "h.db"), log_dir=str(tmp_path / "logs"))
    code, payload, text = _run_json(["healthcheck", "--json"])

    assert code == cli.EXIT_OK
    assert payload["status"] == "ready"
    assert payload["database"]["writable"] is True
    assert payload["missing_env"] == []
    # 端点与凭据连掩码值都不给：只回布尔
    assert PACS_STUB_TOKEN not in text
    assert EMR_STUB_TOKEN not in text
    assert dicom.base_url not in text


def test_json_flag_keeps_stdout_machine_readable(clean_env, full_env, monkeypatch,
                                                 tmp_path, stubs):
    """``--json`` 时 stdout 上**只有一个 JSON 对象**，日志一行都不许混进去。

    这是 ``cxrc dry-run ... --json | jq`` 能不能用的分界：日志挤在 stdout 上，
    ``json.loads`` 在第一行就炸，运维脚本会误判成服务没起来。用 dry-run 而非
    healthcheck 验证，因为前者在 ``--json`` 下仍然打「开始 / 结果 / 结论」三段日志
    （healthcheck 的信息全在响应体里，``--json`` 分支本就不另打日志），日志换流
    这件事只有前者证得了。
    """
    dicom, emr = stubs
    now, prior = _sample_studies()
    _wire(monkeypatch, full_env, dicom, emr,
          db_path=str(tmp_path / "prod.db"), log_dir=str(tmp_path / "logs"))
    out, err = io.StringIO(), io.StringIO()
    code = cli.main(
        _dry_run_argv(now, prior, db_path=str(tmp_path / "dry.db")) + ["--json"],
        stdout=out, stderr=err,
    )

    assert code == cli.EXIT_OK
    payload = json.loads(out.getvalue())  # 整个 stdout 就是一个 JSON 文档
    assert payload["出站写调用"] == 0
    assert "dry-run | " not in out.getvalue(), "stdout 上不许混进日志行"
    assert "dry-run | 开始" in err.getvalue(), "日志改走 stderr，一行都不能少"
    assert "dry-run | 结论" in err.getvalue()
    assert dicom.received == [] and emr.received == []


def test_healthcheck_not_ready_names_the_missing_env_var(clean_env, full_env, monkeypatch,
                                                          tmp_path, stubs):
    dicom, emr = stubs
    _wire(monkeypatch, full_env, dicom, emr,
          db_path=str(tmp_path / "h.db"), log_dir=str(tmp_path / "logs"))
    monkeypatch.delenv("PACS_STOW_BASE_URL")
    code, payload, _ = _run_json(["healthcheck", "--json"])

    assert code == cli.EXIT_NOT_READY
    assert payload["status"] == "not_ready"
    assert "PACS_STOW_BASE_URL" in payload["missing_env"]


def test_healthcheck_human_output_reports_status(clean_env, full_env, monkeypatch,
                                                 tmp_path, stubs):
    dicom, emr = stubs
    _wire(monkeypatch, full_env, dicom, emr,
          db_path=str(tmp_path / "h.db"), log_dir=str(tmp_path / "logs"))
    code, text = _run(["healthcheck"])

    assert code == cli.EXIT_OK
    assert "healthcheck | 结论" in text
    assert "状态=ready" in text
    assert PACS_STUB_TOKEN not in text


# ---------------------------------------------------------------- dry-run
def test_dry_run_makes_zero_outbound_writes(clean_env, full_env, monkeypatch, tmp_path, stubs):
    """核心验收：整套跑完，PACS STOW 与 EMR 随访的**服务端收到次数**都是 0。"""
    dicom, emr = stubs
    now, prior = _sample_studies()
    _wire(monkeypatch, full_env, dicom, emr,
          db_path=str(tmp_path / "prod.db"), log_dir=str(tmp_path / "logs"))
    code, text = _run(_dry_run_argv(now, prior))

    assert code == cli.EXIT_OK
    assert dicom.received == []  # 服务端计数，不是客户端自报
    assert emr.received == []
    # 摘要里逐项打印，键值对是 emit 的 `项=… 值=…` 形式
    assert "项=出站写调用 值=0" in text
    assert "状态=跑通且未写回" in text


def test_dry_run_renders_both_outbound_payloads_without_sending(
    clean_env, full_env, monkeypatch, tmp_path, stubs
):
    dicom, emr = stubs
    now, prior = _sample_studies()
    _wire(monkeypatch, full_env, dicom, emr,
          db_path=str(tmp_path / "prod.db"), log_dir=str(tmp_path / "logs"))
    code, payload, _ = _run_json(
        _dry_run_argv(now, prior, db_path=str(tmp_path / "dry.db")) + ["--json"]
    )

    assert code == cli.EXIT_OK
    assert payload["条目状态"] == STATUS_PENDING_CONFIRMATION
    assert payload["结论"] in ALL_VERDICTS
    assert payload["STOW路径"].endswith(f"/studies/{now}")
    assert payload["STOW报文字节"] > 0
    assert payload["SR实例UID"]
    assert payload["随访条目数"] == 1
    assert payload["随访文档幂等键"]
    assert payload["留痕文件"].endswith(".json")
    assert Path(payload["留痕文件"]).exists()
    assert dicom.received == [] and emr.received == []


def test_dry_run_never_reaches_confirmed_state(clean_env, full_env, monkeypatch,
                                                tmp_path, stubs):
    """演练跑完了、条目也落库了，但状态必须仍停在「待医师确认」——不许自证已回写。"""
    dicom, emr = stubs
    now, prior = _sample_studies()
    dry_db = tmp_path / "dry.db"
    _wire(monkeypatch, full_env, dicom, emr,
          db_path=str(tmp_path / "prod.db"), log_dir=str(tmp_path / "logs"))
    code, payload, _ = _run_json(_dry_run_argv(now, prior, db_path=str(dry_db)) + ["--json"])
    assert code == cli.EXIT_OK

    with ItemStore(str(dry_db)) as store:
        rows = store.list_items(accession_no=ACCESSION_NOW)
        assert [r["status"] for r in rows] == [STATUS_PENDING_CONFIRMATION]
        store.assert_no_patient_identity()
    assert dicom.received == [] and emr.received == []


def test_dry_run_writes_to_scratch_db_not_production(clean_env, full_env, monkeypatch,
                                                     tmp_path, stubs):
    dicom, emr = stubs
    now, prior = _sample_studies()
    prod_db = tmp_path / "prod.db"
    _wire(monkeypatch, full_env, dicom, emr,
          db_path=str(prod_db), log_dir=str(tmp_path / "logs"))
    code, payload, _ = _run_json(_dry_run_argv(now, prior) + ["--json"])

    assert code == cli.EXIT_OK
    assert payload["临时库"] == f"{prod_db}{cli.DRYRUN_DB_SUFFIX}"
    assert Path(f"{prod_db}{cli.DRYRUN_DB_SUFFIX}").exists()
    assert not prod_db.exists(), "演练不得在生产台账上建库"


def test_dry_run_output_has_no_patient_identity_or_credential(
    clean_env, full_env, monkeypatch, tmp_path, stubs
):
    dicom, emr = stubs
    now, prior = _sample_studies()
    _wire(monkeypatch, full_env, dicom, emr,
          db_path=str(tmp_path / "prod.db"), log_dir=str(tmp_path / "logs"))
    _, text = _run(_dry_run_argv(now, prior))

    assert EMPI not in text
    assert "DEMO-EMPI" not in text
    for secret in (PACS_STUB_TOKEN, EMR_STUB_TOKEN, full_env["MODEL_API_KEY"]):
        assert secret not in text


def test_dry_run_not_ready_without_env(clean_env, tmp_path):
    """没配齐环境变量就不许开跑——演练也不例外，不拿半套配置去碰真 PACS。"""
    code, text = _run(_dry_run_argv("1.2.3", "1.2.4", db_path=str(tmp_path / "d.db")))
    assert code == cli.EXIT_NOT_READY
    assert "dry-run | 未执行" in text


def test_dry_run_reports_failure_exit_code(clean_env, full_env, monkeypatch, tmp_path, stubs):
    """编排本体失败要给 EXIT_FAILED，而不是把 traceback 甩给人脸。"""
    dicom, emr = stubs
    now, _prior = _sample_studies()
    _wire(monkeypatch, full_env, dicom, emr,
          db_path=str(tmp_path / "prod.db"), log_dir=str(tmp_path / "logs"))
    code, text = _run(
        _dry_run_argv(now, "9.9.9-does-not-exist", db_path=str(tmp_path / "d.db"))
    )
    assert code == cli.EXIT_FAILED
    assert "dry-run | 失败" in text
    assert dicom.received == [] and emr.received == []


# ---------------------------------------------------------------- recompute
def test_recompute_matches_online_fingerprint(clean_env, full_env, monkeypatch, tmp_path, stubs):
    """先在线跑一遍拿指纹，再用 CLI 复算：指纹逐字相同、退出码 0。"""
    dicom, emr = stubs
    log_dir = str(tmp_path / "logs")
    online_fp = _online_fingerprint(full_env, dicom, emr, str(tmp_path / "online.db"), log_dir)
    assert (tmp_path / "logs" / ledger_filename(IDEMPOTENCY_KEY)).exists()

    code, payload, text = _run_json(
        [
            "recompute",
            "--idempotency-key", IDEMPOTENCY_KEY,
            "--log-dir", log_dir,
            "--fingerprint", online_fp,
            "--json",
        ]
    )

    assert code == cli.EXIT_OK
    assert payload["found"] is True
    assert payload["self_consistent"] is True
    assert payload["recorded_fingerprint"] == online_fp
    assert payload["recomputed_fingerprint"] == online_fp
    assert payload["entry_count"] > 0
    assert IDEMPOTENCY_KEY in text
    assert EMPI not in text


def test_recompute_missing_ledger(clean_env, full_env, monkeypatch, tmp_path, stubs):
    dicom, emr = stubs
    log_dir = str(tmp_path / "logs")
    _wire(monkeypatch, full_env, dicom, emr,
          db_path=str(tmp_path / "prod.db"), log_dir=log_dir)
    code, payload, _ = _run_json(
        ["recompute", "--idempotency-key", "不存在的键", "--log-dir", log_dir, "--json"]
    )
    assert code == cli.EXIT_MISSING
    assert payload["found"] is False


def test_recompute_detects_tampered_ledger(clean_env, full_env, monkeypatch, tmp_path, stubs):
    """有人改过留痕里的工具回显：自洽性必须失败，退出码 4 而不是「一致」。"""
    dicom, emr = stubs
    log_dir = tmp_path / "logs"
    _online_fingerprint(full_env, dicom, emr, str(tmp_path / "online.db"), str(log_dir))
    path = log_dir / ledger_filename(IDEMPOTENCY_KEY)
    payload = json.loads(path.read_text(encoding="utf-8"))
    first = payload["tool_calls"][0]
    first["content"] = str(first.get("content", "")) + "（被人改过）"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    code, result, _ = _run_json(
        ["recompute", "--idempotency-key", IDEMPOTENCY_KEY, "--log-dir", str(log_dir), "--json"]
    )
    assert code == cli.EXIT_MISMATCH
    assert result["self_consistent"] is False
    assert result["recorded_fingerprint"] != result["recomputed_fingerprint"]


def test_recompute_mismatch_against_online_fingerprint(clean_env, full_env, monkeypatch,
                                                       tmp_path, stubs):
    """留痕自身没问题，只是与传入的在线指纹不是同一串——两种不一致要分开报。"""
    dicom, emr = stubs
    log_dir = str(tmp_path / "logs")
    _online_fingerprint(full_env, dicom, emr, str(tmp_path / "online.db"), log_dir)
    code, payload, _ = _run_json(
        [
            "recompute",
            "--idempotency-key", IDEMPOTENCY_KEY,
            "--log-dir", log_dir,
            "--fingerprint", "deadbeefdeadbeef",
            "--json",
        ]
    )
    assert code == cli.EXIT_MISMATCH
    assert payload["self_consistent"] is True
    assert payload["recorded_fingerprint"] == payload["recomputed_fingerprint"]
    assert payload["recomputed_fingerprint"] != "deadbeefdeadbeef"


def test_recompute_human_output_has_no_credential(clean_env, full_env, monkeypatch,
                                                  tmp_path, stubs):
    dicom, emr = stubs
    log_dir = str(tmp_path / "logs")
    _online_fingerprint(full_env, dicom, emr, str(tmp_path / "online.db"), log_dir)
    code, text = _run(["recompute", "--idempotency-key", IDEMPOTENCY_KEY, "--log-dir", log_dir])

    assert code == cli.EXIT_OK
    for secret in (PACS_STUB_TOKEN, EMR_STUB_TOKEN, full_env["MODEL_API_KEY"], EMPI):
        assert secret not in text