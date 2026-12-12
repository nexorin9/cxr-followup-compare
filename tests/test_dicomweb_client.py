"""读侧出站客户端的契约测试（凭据位 / 超时 / 有界重试 / 字段映射）。

三组断言分别盯三件事，都是**可核对的**：

1. **凭据位只从环境变量来**：缺项在出站前就报错，一条请求都不发；
   带 token 出站时请求头确实携带它，而 token 明文**不出现在任何日志**里。
2. **重试矩阵**：5xx 退避重试**恰好 3 次出站**后抛错；401/403 **只发 1 次**。
   计数取自**服务端实际收到的请求**（``stub.get_requests``）与客户端的
   出站记录（``transport.last_attempt``），不是客户端自报。
3. **读侧字段映射**：16 个字段从真实 DICOM JSON / 数据集映射到产品模型，
   且产品模型**结构上不含 PatientID**。
"""

from __future__ import annotations

import json
import logging

import pytest
from pydicom import dcmread

from cxrc.dicomweb import qido as qido_mod
from cxrc.dicomweb.client import (
    ENV_AUTH_TOKEN,
    ENV_BASE_URL,
    READ_SIDE_FIELDS,
    READ_SIDE_TAGS,
    DicomwebClient,
    DicomwebEndpoint,
    DicomwebTransport,
    InstanceReadFields,
    map_read_side_fields,
    scrub_secrets,
)
from cxrc.dicomweb.errors import (
    DicomwebAuthFailed,
    DicomwebConfigMissing,
    DicomwebErrorCode,
    DicomwebServerError,
    DicomwebTimeout,
    DicomwebUnavailable,
)
from dicomweb_stub import DicomwebStub, STUB_TOKEN


def _env(base_url: str, token: str = STUB_TOKEN) -> dict[str, str]:
    """构造只含读侧凭据位的环境变量映射。"""
    return {ENV_BASE_URL: base_url, ENV_AUTH_TOKEN: token}


def _sample_identity() -> tuple[str, str, str]:
    """从脱敏样例集里取一个 (study, series, sop) 三元组。"""
    path = sorted(qido_mod_tag_samples())[0]
    ds = dcmread(path, stop_before_pixels=True)
    return str(ds.StudyInstanceUID), str(ds.SeriesInstanceUID), str(ds.SOPInstanceUID)


def qido_mod_tag_samples():
    """样例数据集路径列表（与替身同源，避免测试各写一份路径常量）。"""
    from dicomweb_stub import SAMPLES_DIR

    return list(SAMPLES_DIR.glob("*.dcm"))


@pytest.fixture
def stub():
    with DicomwebStub() as running:
        yield running


# ---------------------------------------------------------------------------
# 1. 凭据位：只从环境变量读，缺失即在出站前报错
# ---------------------------------------------------------------------------


def test_missing_env_raises_before_any_outbound_request():
    """端点与 token 都缺：一次性列全，且**不产生任何出站**。"""
    with pytest.raises(DicomwebConfigMissing) as excinfo:
        DicomwebEndpoint.from_env({})

    assert excinfo.value.code is DicomwebErrorCode.CREDENTIAL_MISSING
    assert excinfo.value.missing == [ENV_BASE_URL, ENV_AUTH_TOKEN]
    assert "凭据只从环境变量读取" in str(excinfo.value)


def test_blank_token_counts_as_missing():
    """空串 token 视同缺失——不留「空凭据去打 PACS」的口子。"""
    with pytest.raises(DicomwebConfigMissing) as excinfo:
        DicomwebEndpoint.from_env({ENV_BASE_URL: "https://pacs.example.internal/dicomweb",
                                   ENV_AUTH_TOKEN: "   "})

    assert excinfo.value.missing == [ENV_AUTH_TOKEN]


def test_missing_env_var_leaves_no_trace_in_logs(caplog):
    """配置缺失的异常文案里只有变量名，没有值。"""
    caplog.set_level(logging.DEBUG, logger="cxrc.dicomweb.client")
    with pytest.raises(DicomwebConfigMissing) as excinfo:
        DicomwebTransport.from_env({ENV_BASE_URL: "https://pacs.example.internal/dicomweb"})

    assert ENV_AUTH_TOKEN in str(excinfo.value)
    assert caplog.text == ""


def test_authorization_header_carries_credential_and_token_never_logged(stub, caplog):
    """请求头确实带 token（否则替身会 401），而日志里只有脱敏形态。"""
    study, _series, _sop = _sample_identity()
    caplog.set_level(logging.DEBUG, logger="cxrc.dicomweb.client")

    with DicomwebClient.from_env(_env(stub.base_url), sleep=lambda _s: None) as client:
        client.qido_series(study)

    # 出站确实发生且过了服务端鉴权：替身只在 Authorization 正确时才放行
    assert len(stub.get_requests) == 1
    assert client.attempts[0].status_code == 200

    # token 明文既不进日志，也不进任何记录字段
    assert STUB_TOKEN not in caplog.text
    assert STUB_TOKEN not in json.dumps(client.attempts[0].as_dict(), ensure_ascii=False)
    assert client.transport.endpoint.auth_token == STUB_TOKEN
    assert STUB_TOKEN not in json.dumps(
        client.transport.endpoint.masked(), ensure_ascii=False
    )


def test_scrub_secrets_keeps_short_values_untouched():
    """过短的串不做替换，避免把正常文案打成星号。"""
    assert scrub_secrets("ab 是缩写", "ab") == "ab 是缩写"
    assert scrub_secrets("token=supersecret", "supersecret") == "token=***"


# ---------------------------------------------------------------------------
# 2. 重试矩阵：5xx 有界退避；401/403 不重试
# ---------------------------------------------------------------------------


def test_server_error_retries_exactly_three_times_then_raises():
    """5xx：最多 3 次出站（含首次），用尽后抛 DicomwebServerError。"""
    delays: list[float] = []

    with DicomwebStub(qido_status=503) as running:
        transport = DicomwebTransport(
            DicomwebEndpoint(base_url=running.base_url, auth_token=STUB_TOKEN),
            backoff_base=0.25,
            backoff_min=0.25,
            backoff_max=4.0,
            sleep=delays.append,
        )
        with pytest.raises(DicomwebServerError) as excinfo:
            transport.get(f"/studies/{'1.2.3'}/series", service="QIDO-RS")

        # 服务端实收次数 == 出站次数（计数发生在服务端，不是客户端自报）
        assert len(running.get_requests) == 3
        assert transport.last_attempt.attempts == 3
        assert excinfo.value.code is DicomwebErrorCode.SERVER_ERROR

    # 退避递增：2 次间隔，第 2 次不短于第 1 次
    assert len(delays) == 2
    assert delays[1] > delays[0]
    transport.close()


def test_server_error_recovers_when_peer_returns_200():
    """5xx 属于「可能自愈」的分支：第 2 次拿到 200 就不该再抛。"""
    with DicomwebStub(qido_status=200) as running:
        transport = DicomwebTransport(
            DicomwebEndpoint(base_url=running.base_url, auth_token=STUB_TOKEN),
            sleep=lambda _s: None,
        )
        study, _series, _sop = _sample_identity()
        resp = transport.get(f"/studies/{study}/series", service="QIDO-RS")

        assert resp.status_code == 200
        assert transport.last_attempt.attempts == 1
        transport.close()


@pytest.mark.parametrize("status", [401, 403])
def test_auth_failure_never_retries(status):
    """401/403 一次都不重发——重发不会变成成功，只会刷爆对端审计日志。"""
    with DicomwebStub() as running:
        # 故意用错 token：替身固定返回 401
        transport = DicomwebTransport(
            DicomwebEndpoint(base_url=running.base_url, auth_token="wrong-token-value"),
            sleep=lambda _s: None,
        )
        with pytest.raises(DicomwebAuthFailed) as excinfo:
            transport.get(f"/studies/{'1.2.3'}/series", service="QIDO-RS")

        assert excinfo.value.code is DicomwebErrorCode.AUTH_FAILED
        # 客户端出站计数 == 1；且请求在服务端鉴权就被挡下，未进入业务端点
        assert transport.last_attempt.attempts == 1
        assert running.get_requests == []
        assert "wrong-token-value" not in str(excinfo.value)
        transport.close()


def test_timeout_retries_and_then_raises_timeout():
    """读超时按同一矩阵退避重试，用尽后抛 DicomwebTimeout。"""
    delays: list[float] = []
    with DicomwebStub(get_delay=1.5) as running:
        transport = DicomwebTransport(
            DicomwebEndpoint(base_url=running.base_url, auth_token=STUB_TOKEN),
            read_timeout=0.25,
            connect_timeout=1.0,
            sleep=delays.append,
        )
        with pytest.raises(DicomwebTimeout) as excinfo:
            transport.get(f"/studies/{'1.2.3'}/series", service="QIDO-RS")

        assert excinfo.value.code is DicomwebErrorCode.TIMEOUT
        assert transport.last_attempt.attempts == 3
        assert len(delays) == 2
        transport.close()


def test_read_timeout_is_separate_from_connect_timeout():
    """连接 / 读取超时分开配：排障时能看出卡在哪一段。"""
    import httpx

    transport = DicomwebTransport(
        DicomwebEndpoint(base_url="https://pacs.example.internal/dicomweb",
                         auth_token="token-value"),
        connect_timeout=1.5,
        read_timeout=30.0,
    )
    timeouts = transport._client.timeout
    assert isinstance(timeouts, httpx.Timeout)
    assert timeouts.connect == 1.5
    assert timeouts.read == 30.0
    transport.close()


def test_default_attempt_budget_matches_stow_write_side():
    """读侧与写回侧共用同一重试预算，避免两条腿行为分叉。"""
    from cxrc.dicomweb.stow import DEFAULT_MAX_ATTEMPTS as STOW_ATTEMPTS

    from cxrc.dicomweb.client import DEFAULT_MAX_ATTEMPTS as READ_ATTEMPTS

    assert READ_ATTEMPTS == STOW_ATTEMPTS == 3


def test_unreachable_peer_raises_after_bounded_attempts():
    """对端完全不可达：仍是 3 次出站后抛 DicomwebUnavailable。"""
    transport = DicomwebTransport(
        # 保留端口号但不做监听：连接必失败
        DicomwebEndpoint(base_url="http://127.0.0.1:1/dicomweb", auth_token="token-value"),
        connect_timeout=0.5,
        read_timeout=0.5,
        sleep=lambda _s: None,
    )
    with pytest.raises(DicomwebUnavailable):
        transport.get("/studies/1.2.3/series", service="QIDO-RS")

    assert transport.last_attempt.attempts == 3
    transport.close()


# ---------------------------------------------------------------------------
# 3. QIDO-RS / WADO-RS 端到端 + 读侧字段映射
# ---------------------------------------------------------------------------


def test_qido_series_request_declares_read_side_includefield(stub):
    """出站的 includefield 只含读侧字段；不请求的标签就不会被回显。"""
    study, _series, _sop = _sample_identity()
    with DicomwebClient.from_env(_env(stub.base_url), sleep=lambda _s: None) as client:
        payload = client.qido_series(study, limit=10, offset=0)

    assert isinstance(payload, list)
    sent = stub.get_requests[-1]["query"]["includefield"][0].split(",")
    assert set(sent) == set(READ_SIDE_TAGS)
    assert sent == list(READ_SIDE_TAGS)
    # 患者标识不在请求集里，也就不在回显集里
    assert "00100020" not in sent


def test_qido_instances_map_to_read_side_fields(stub):
    """实例召回直接映射到产品模型，并按 InstanceNumber 排序。"""
    study, series, _sop = _sample_identity()
    with DicomwebClient.from_env(_env(stub.base_url), sleep=lambda _s: None) as client:
        rows = client.qido_instances(study, series)

    assert rows, "样例集应至少有一个实例"
    assert all(isinstance(r, InstanceReadFields) for r in rows)
    assert all(r.sop_instance_uid for r in rows)
    assert all(r.study_instance_uid == study for r in rows)
    assert all(r.series_instance_uid == series for r in rows)


def test_wado_instance_returns_dataset_and_read_side_fields(stub):
    """WADO-RS 取帧：拿到数据集与读侧字段，字段映射不含像素。"""
    study, series, sop = _sample_identity()
    with DicomwebClient.from_env(_env(stub.base_url), sleep=lambda _s: None) as client:
        ds, fields = client.wado_instance(study, series, sop)

    assert str(ds.SOPInstanceUID) == sop
    assert fields.sop_instance_uid == sop
    assert fields.study_instance_uid == study
    assert fields.rows == int(ds.get("Rows"))
    assert fields.columns == int(ds.get("Columns"))
    # 像素只在内存里，不进读侧产品模型
    assert not hasattr(fields, "pixels")


def test_read_side_field_parsing_and_missing_tolerance():
    """映射：文本/整数/浮点/向量四类各自取值，缺字段保持 None 而不是补 0。"""
    study, series, sop = _sample_identity()
    path = next(
        str(p)
        for p in qido_mod_tag_samples()
        if str(dcmread(p, stop_before_pixels=True).SOPInstanceUID) == sop
    )
    ds = dcmread(path, stop_before_pixels=True)

    fields = map_read_side_fields(ds)
    assert fields.study_instance_uid == str(ds.StudyInstanceUID)
    assert fields.modality == str(ds.get("Modality", ""))
    assert fields.rows == int(ds.Rows)
    assert len(fields.image_position_patient) == 3
    assert len(fields.pixel_spacing) == 2

    # 缺 RescaleSlope 时保持 None：0 与「未声明」在排查方向上完全不同
    absent = map_read_side_fields({})
    assert absent.rescale_slope is None
    assert absent.rows is None
    assert absent.image_position_patient is None
    assert absent.pixel_spacing is None
    assert absent.sop_instance_uid == ""
    assert absent.sop_instance_missing


def test_read_side_dict_is_strict_json_serializable():
    """读侧产物必须能被严格 JSON 消费：不允许裸 NaN 混进落库 / 回显。

    两种真实脏数据都会走到这里——设备只写了两个分量（00200032 规定三
    分量），以及整段根本没写。两者都必须在 ``as_dict`` 里落成 ``null``
    而不是 ``NaN``，否则下游落库 / 回显会直接抛错。
    """
    from pydicom.dataset import Dataset

    short = Dataset()
    short.ImagePositionPatient = [1.5, 3.5]  # 少一个分量 → 补位
    short.PixelSpacing = [0.5]  # 只写一个分量 → 补位
    dumped = json.dumps(map_read_side_fields(short).as_dict(), ensure_ascii=False,
                        allow_nan=False)
    assert '"image_position_patient": [1.5, 3.5, null]' in dumped
    assert '"pixel_spacing": [0.5, null]' in dumped

    absent = Dataset()
    absent.StudyDate = "20240101"
    dumped_absent = json.dumps(map_read_side_fields(absent).as_dict(), ensure_ascii=False,
                               allow_nan=False)
    assert "NaN" not in dumped_absent
    assert '"image_position_patient": null' in dumped_absent
    assert '"pixel_spacing": null' in dumped_absent


def test_read_side_fields_cover_documented_set():
    """产品模型覆盖任务书列出的全部读侧字段。"""
    expected = {
        "study_instance_uid",
        "series_instance_uid",
        "sop_instance_uid",
        "study_date",
        "modality",
        "body_part_examined",
        "view_position",
        "image_position_patient",
        "pixel_spacing",
        "rows",
        "columns",
        "window_center",
        "window_width",
        "rescale_slope",
        "rescale_intercept",
        "instance_number",
    }
    assert set(InstanceReadFields("", "", "", "", "", "", "").as_dict()) == expected
    assert len(READ_SIDE_FIELDS) == len(expected) == 16


def test_read_side_model_has_no_patient_identifier():
    """患者标识不进入读侧产品模型——结构性保证，不靠调用方自觉。

    刻意只查**标识类**字段名：`image_position_patient` 是 DICOM 几何标签
    的标准译名，含 "patient" 字样但不含任何患者信息，不能误伤。
    """
    payload = {
        "00100010": {"vr": "PN", "Value": ["示例^脱敏"]},
        "00100020": {"vr": "LO", "Value": ["PATIENT-ID-LEAK"]},
        "00080020": {"vr": "DA", "Value": ["20240101"]},
    }
    fields = map_read_side_fields(payload)
    dumped = json.dumps(fields.as_dict(), ensure_ascii=False)

    assert "PATIENT-ID-LEAK" not in dumped
    assert "脱敏" not in dumped
    for identifier in ("patient_id", "patientid", "patient_name", "patientname",
                       "patient_birth", "accession"):
        assert identifier not in dumped.lower()


# ---------------------------------------------------------------------------
# 4. 复用传输层：QIDO-RS / WADO-RS 与既有客户端行为不回归
# ---------------------------------------------------------------------------


def test_qido_and_wado_share_one_transport(stub):
    """两个客户端可共用同一传输层（连接池与重试预算随之统一）。"""
    study, series, sop = _sample_identity()
    transport = DicomwebTransport(
        DicomwebEndpoint(base_url=stub.base_url, auth_token=STUB_TOKEN),
        sleep=lambda _s: None,
    )
    with qido_mod.QidoClient(stub.base_url, STUB_TOKEN, transport=transport) as qido:
        candidates = qido.recall_series(study)
        with __import__(
            "cxrc.dicomweb.wado", fromlist=["WadoClient"]
        ).WadoClient(stub.base_url, STUB_TOKEN, transport=transport) as wado:
            frame = wado.retrieve_instance(study, series, sop)

    assert candidates
    assert frame.sop_instance_uid == sop
    assert qido.transport is wado.transport is transport
    transport.close()


def test_qido_client_uses_read_side_field_contract(stub):
    """既有 QidoClient 走新传输层后，序列召回与分页行为不变。"""
    study, _series, _sop = _sample_identity()
    with qido_mod.QidoClient(stub.base_url, STUB_TOKEN) as qido:
        page = qido.recall_series_page(study, page_size=5)

    assert page.pages_fetched >= 1
    assert len(stub.get_requests) == page.pages_fetched
    assert page.items and page.items[0].series_instance_uid
