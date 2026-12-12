"""M1 QIDO-RS 历史序列召回的契约测试。

覆盖任务书四步：查询条件出参、分页上限、按 StudyDate 倒序、错误码映射。
断言落在**服务端**记录的收发上（``stub.get_requests``），不是客户端自报。
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydicom import dcmread

from cxrc.dicomweb.errors import (
    CODE_TO_EXCEPTION,
    DicomwebAuthFailed,
    DicomwebBadRequest,
    DicomwebError,
    DicomwebErrorCode,
    DicomwebNotFound,
    DicomwebServerError,
    DicomwebTimeout,
)
from cxrc.dicomweb.qido import (
    DEFAULT_MAX_PAGES,
    QidoClient,
    SeriesCandidate,
    parse_study_date,
    sort_series_by_study_date_desc,
)

from dicomweb_stub import SAMPLES_DIR, STUB_TOKEN, DicomwebStub

#: 「本次检查」study 的两条序列（AP / PA），UID 从样例文件读，避免写死后随样例更新而失效
NOW_STUDY_UID = str(dcmread(str(SAMPLES_DIR / "sample_now_ap.dcm"), stop_before_pixels=True).StudyInstanceUID)


def _client(base_url: str, token: str = STUB_TOKEN, *, timeout: float = 5.0) -> QidoClient:
    return QidoClient(base_url, token, timeout=timeout)


def _series_qido_requests(stub: DicomwebStub) -> list[dict]:
    """筛出真正落在 QIDO-RS 序列端点上的读请求。"""
    return [r for r in stub.get_requests if r["path"].endswith("/series")]


def _build_multi_date_study(tmp_path: Path) -> tuple[Path, str]:
    """造一个含 3 条序列的检查：新片在前、中间一条**缺 StudyDate**、老片在末。"""
    target = tmp_path / "samples"
    target.mkdir()
    study_uid = "1.2.826.0.1.3680043.9.7433.1.99990001.1"
    specs = [
        ("a_ap.dcm", "sample_now_ap.dcm", "20260920", "1"),
        ("b_pa.dcm", "sample_now_pa.dcm", None, "2"),
        ("c_old.dcm", "sample_prior_pa.dcm", "20260120", "3"),
    ]
    for name, source, study_date, series_no in specs:
        ds = dcmread(str(SAMPLES_DIR / source))
        ds.StudyInstanceUID = study_uid
        ds.SeriesNumber = int(series_no)
        if study_date:
            ds.StudyDate = study_date
        else:
            del ds.StudyDate
        try:
            ds.save_as(str(target / name), enforce_file_format=False)
        except TypeError:  # pydicom < 3.0 无该参数
            ds.save_as(str(target / name))
    return target, study_uid


# -- 查询条件出参 ---------------------------------------------------------


def test_query_carries_filters_and_includefield():
    with DicomwebStub() as stub:
        with _client(stub.base_url) as qido:
            items = qido.recall_series(NOW_STUDY_UID, page_size=50)
        query = _series_qido_requests(stub)[0]["query"]

    assert len(items) == 2  # 本次检查下 AP + PA 两条序列
    assert query["Modality"] == ["DX"]
    assert query["BodyPartExamined"] == ["CHEST"]
    # includefield 用八位十六进制 tag 表达，且带上限位（PS3.18 §6.7.1.2）
    assert set(query["includefield"][0].split(",")) >= {"0020000D", "0020000E", "00080020"}
    assert query["limit"] == ["50"]
    assert query["offset"] == ["0"]


def test_candidate_carries_no_patient_identity():
    """召回链路上不得回传 PatientID。"""
    with DicomwebStub() as stub:
        with _client(stub.base_url) as qido:
            page = qido.recall_series_page(NOW_STUDY_UID)

    for item in page.items:
        assert "PatientID" not in item.as_dict()
        assert set(item.as_dict()) == {
            "study_instance_uid",
            "series_instance_uid",
            "modality",
            "body_part_examined",
            "view_position",
            "study_date",
            "instance_count",
        }
    # 替身是真实 HTTP 往返：响应里出现 PatientID 说明 includefield 漏了
    assert "00100020" not in stub.get_requests[0]["query"]["includefield"][0]


# -- 分页与上限 -----------------------------------------------------------


def test_pagination_walks_pages_with_increasing_offset():
    """两条序列、页大小 1：翻满页后靠「不满页即到底」终止（多发一次空页请求）。"""
    with DicomwebStub() as stub:
        with _client(stub.base_url) as qido:
            page = qido.recall_series_page(NOW_STUDY_UID, page_size=1)
        offsets = [r["query"]["offset"][0] for r in _series_qido_requests(stub)]

    assert page.pages_fetched == 3  # 满页、满页、空页
    assert offsets == ["0", "1", "2"]  # 每页按上一页长度推进 offset
    assert [i.study_instance_uid for i in page.items] == [NOW_STUDY_UID] * 2
    assert page.truncated is False


def test_unfilled_page_stops_fetch():
    """不满页即到底，不多发一次出站请求。"""
    with DicomwebStub() as stub:
        with _client(stub.base_url) as qido:
            page = qido.recall_series_page(NOW_STUDY_UID, page_size=5)
        qido_calls = _series_qido_requests(stub)

    assert page.pages_fetched == 1
    assert len(qido_calls) == 1 <= DEFAULT_MAX_PAGES
    assert page.truncated is False


def test_max_pages_caps_unbounded_fetch():
    """页数上限生效：出站请求数不超过 max_pages，且显式上报 truncated。"""
    cap = 2
    with DicomwebStub() as stub:
        with _client(stub.base_url) as qido:
            page = qido.recall_series_page(NOW_STUDY_UID, page_size=1, max_pages=cap)
        calls = _series_qido_requests(stub)

    assert len(calls) == cap <= DEFAULT_MAX_PAGES  # 服务端真实收发次数
    assert page.pages_fetched == cap
    assert len(page.items) == cap
    assert page.truncated is True  # 满页且已到上限 = 候选可能不全，不静默


@pytest.mark.parametrize("bad", [0, -1, 201])
def test_invalid_page_size_rejected_before_egress(bad: int):
    with DicomwebStub() as stub:
        with _client(stub.base_url) as qido:
            with pytest.raises(DicomwebBadRequest):
                qido.recall_series_page(NOW_STUDY_UID, page_size=bad)
        assert _series_qido_requests(stub) == []  # 参数非法不发请求


# -- StudyDate 倒序 -------------------------------------------------------


def test_study_date_descending_with_missing_date_last(tmp_path: Path):
    samples, study_uid = _build_multi_date_study(tmp_path)
    with DicomwebStub(samples) as stub:
        with _client(stub.base_url) as qido:
            page = qido.recall_series_page(study_uid, page_size=10)

    dates = [item.study_date for item in page.items]
    assert dates[:2] == ["20260920", "20260120"]  # 新的在前
    assert dates[2] == ""  # 缺 StudyDate 的排到末位，不当作「最早」
    assert page.items[-1].study_date_missing is True
    assert page.items[0].study_date_missing is False


def test_sort_is_stable_for_same_date():
    a = SeriesCandidate("s", "1.2.3.a", "DX", "CHEST", "AP", "20260920", 1)
    b = SeriesCandidate("s", "1.2.3.b", "DX", "CHEST", "PA", "20260920", 1)
    out = sort_series_by_study_date_desc([a, b])
    assert [c.series_instance_uid for c in out] == ["1.2.3.b", "1.2.3.a"]  # UID 兜底，顺序不漂移
    assert [c.series_instance_uid for c in [b, a]] == ["1.2.3.b", "1.2.3.a"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("20260920", (2026, 9, 20)),
        ("20260920101500", (2026, 9, 20)),  # 带时间部分
        ("", None),
        ("20261340", None),  # 非法月日
        ("2026", None),  # 位数不足
    ],
)
def test_study_date_parsing(raw: str, expected):
    parsed = parse_study_date(raw)
    assert (None if parsed is None else (parsed.year, parsed.month, parsed.day)) == expected


# -- 错误码映射 -----------------------------------------------------------


def test_5xx_yields_error_code_not_empty_list():
    with DicomwebStub(qido_status=503) as stub:
        with _client(stub.base_url) as qido:
            with pytest.raises(DicomwebServerError) as excinfo:
                qido.recall_series(NOW_STUDY_UID)

    err = excinfo.value
    assert err.error_code == DicomwebErrorCode.SERVER_ERROR.value == "qido_server_error"
    assert CODE_TO_EXCEPTION[DicomwebErrorCode.SERVER_ERROR] is DicomwebServerError


def test_timeout_yields_timeout_code():
    with DicomwebStub(get_delay=0.6) as stub:
        with _client(stub.base_url, timeout=0.05) as qido:
            with pytest.raises(DicomwebTimeout) as excinfo:
                qido.recall_series(NOW_STUDY_UID)

    assert excinfo.value.error_code == DicomwebErrorCode.TIMEOUT.value
    assert isinstance(excinfo.value, DicomwebError)


def test_bad_token_yields_auth_code_without_leaking_token():
    with DicomwebStub() as stub:
        with _client(stub.base_url, token="wrong-token") as qido:
            with pytest.raises(DicomwebAuthFailed) as excinfo:
                qido.recall_series(NOW_STUDY_UID)

    err = excinfo.value
    assert err.error_code == DicomwebErrorCode.AUTH_FAILED.value
    assert "wrong-token" not in str(err)


def test_unknown_study_yields_not_found_code():
    with DicomwebStub() as stub:
        with _client(stub.base_url) as qido:
            with pytest.raises(DicomwebNotFound) as excinfo:
                qido.recall_series("9.9.9.9")

    assert excinfo.value.error_code == DicomwebErrorCode.NOT_FOUND.value


def test_every_error_code_maps_to_an_exception():
    """错误码是稳定契约：每个码都能反查到异常类。"""
    for code, exc_cls in CODE_TO_EXCEPTION.items():
        assert issubclass(exc_cls, DicomwebError)
        assert exc_cls.code is code
