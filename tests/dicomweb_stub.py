"""测试层的 DICOMweb 协议替身（**只在本目录使用**）。

它是一个真实的本机 HTTP 服务，实现 QIDO-RS / WADO-RS 两个读端点与
STOW-RS 写端点，数据来自 `data/samples/` 下自制的脱敏胸片。用真实 HTTP
而非 python 层 mock，是为了让 httpx 的真实出站路径、`Authorization` 头、
DICOM JSON 解析与 multipart 组包都跑到——替身只挡「服务器」，不挡产品
代码路径。写端点只记录报文并按预设状态码应答，不真的落库。

默认启动路径（`cxrc` 正式运行）从不指向本替身：真实端点由环境变量
`PACS_DICOMWEB_BASE_URL` 给出。
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from pydicom import dcmread
from pydicom.datadict import tag_for_keyword

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "data" / "samples"
STUB_TOKEN = "stub-token-not-a-real-credential"

#: 序列级返回字段（与产品 QIDO 客户端请求的一致性由测试断言覆盖）
SERIES_FIELDS = (
    "StudyInstanceUID",
    "SeriesInstanceUID",
    "Modality",
    "BodyPartExamined",
    "ViewPosition",
    "StudyDate",
    "NumberOfStudyRelatedSeries",
    "SeriesNumber",
    "InstanceNumber",
    "SOPInstanceUID",
)
INSTANCE_FIELDS = (
    "StudyInstanceUID",
    "SeriesInstanceUID",
    "SOPInstanceUID",
    "InstanceNumber",
    "SOPClassUID",
)
#: 实例级必返标识键（PS3.18 §6.7.1.2），includefield 收窄后仍要回
INSTANCE_MANDATORY = (
    "StudyInstanceUID",
    "SeriesInstanceUID",
    "SOPInstanceUID",
    "InstanceNumber",
)


class _Index:
    """按 StudyInstanceUID → SeriesInstanceUID → 实例文件 建立内存索引。"""

    def __init__(self, samples_dir: Path) -> None:
        self.studies: dict[str, dict[str, list[str]]] = {}
        for path in sorted(samples_dir.glob("*.dcm")):
            ds = dcmread(str(path), stop_before_pixels=True)
            study = str(ds.StudyInstanceUID)
            series = str(ds.SeriesInstanceUID)
            self.studies.setdefault(study, {}).setdefault(series, []).append(str(path))

    def series_of(self, study: str) -> list[str]:
        return sorted(self.studies.get(study, {}))

    def instances_of(self, study: str, series: str) -> list[str]:
        return sorted(self.studies.get(study, {}).get(series, []))

    def find_instance(self, study: str, series: str, instance: str) -> str | None:
        for path in self.instances_of(study, series):
            ds = dcmread(path, stop_before_pixels=True)
            if str(ds.SOPInstanceUID) == instance:
                return path
        return None

    def dataset(self, study: str, series: str, instance: str | None = None):
        """读一个样例数据集（无像素），供 QIDO 组装响应。"""
        path = (
            self.find_instance(study, series, instance)
            if instance
            else self.instances_of(study, series)[0]
        )
        return dcmread(path, stop_before_pixels=True)


def _wanted_keywords(requested: list[str], default: tuple[str, ...]) -> list[str]:
    """把 includefield（关键字或八位十六进制 tag）解析成关键字列表。"""
    wanted_tags = {f.strip().upper() for v in requested for f in v.split(",") if f.strip()}
    keywords = []
    for kw in default:
        try:
            tag_hex = f"{int(tag_for_keyword(kw)):08X}"
        except KeyError:  # pragma: no cover
            continue
        if kw.upper() in wanted_tags or tag_hex in wanted_tags:
            keywords.append(kw)
    return keywords


def _filter_fields(ds, requested: list[str], default: tuple[str, ...]) -> dict[str, object]:
    """按 includefield 过滤（真实 DICOMweb 行为）；未请求时返回默认字段集。

    注意：这里**必须**连 PatientID 一起过滤掉——QIDO 只回显请求过的字段，
    而产品客户端从不请求 PatientID，所以真实链路也不会把它带回来。
    """
    if requested:
        # includefield 既可能写关键字也可能写八位十六进制 tag，两种都认
        keywords = _wanted_keywords(requested, default)
    else:
        keywords = list(default)
    obj = ds.to_json_dict()
    out: dict[str, object] = {}
    for keyword in keywords:
        try:
            tag = tag_for_keyword(keyword)
        except KeyError:  # pragma: no cover - 防御未知关键字
            continue
        tag_hex = f"{int(tag):08X}"
        elem = obj.get(tag_hex)
        if elem is not None:
            # 键必须是八位十六进制字符串（Tag 对象直接当键会被 json 序列化成十进制）
            out[tag_hex] = {"vr": elem.get("vr"), "Value": elem.get("Value", [])}
    return out


class _Handler(BaseHTTPRequestHandler):
    index: _Index
    token: str
    #: STOW-RS 应答状态码（契约测试逐分支改写）
    stow_status: int = 200
    #: QIDO-RS 读端点强制状态码（>=400 时直接短路，用于 4xx/5xx 分支）
    qido_status: int = 200
    #: 每个读请求前的固定延迟（秒），用于把客户端推到超时分支
    get_delay: float = 0.0
    #: 服务端实际收到的写回请求，契约测试据此断言「出站调用次数」
    received: list[dict]
    #: 服务端实际收到的读请求（路径 + 查询串），用于断言分页翻页次数
    get_requests: list[dict]

    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: object) -> None:  # noqa: A003
        """替身不打访问日志，避免测试输出噪声。"""

    # -- helpers ----------------------------------------------------------
    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self) -> bool:
        return self.headers.get("Authorization") == f"Bearer {self.token}"

    def _json(self, code: int, payload: object) -> None:
        self._send(code, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json")

    # -- routing ----------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802
        if not self._authorized():
            self._json(401, {"error": "凭据位缺失或无效"})
            return
        parsed = urlparse(self.path)
        parts = [p for p in parsed.path.split("/") if p]
        query = parse_qs(parsed.query)
        # 读请求计数发生在**服务端**：契约测试断言的翻页次数是真实收发次数
        self.get_requests.append({"path": parsed.path, "query": {k: list(v) for k, v in query.items()}})
        if self.get_delay:
            time.sleep(self.get_delay)
        if self.qido_status >= 400:
            self._json(self.qido_status, {"error": f"替身按预设返回 HTTP {self.qido_status}"})
            return
        if len(parts) < 3 or parts[0] != "studies":
            self._json(404, {"error": "仅实现 QIDO-RS / WADO-RS 读端点"})
            return

        study = parts[1]
        if not self.index.series_of(study):
            self._json(404, {"error": "检查不存在"})
            return

        if parts[2] == "series":
            if len(parts) == 3:
                self._qido_series(study, query)
                return
            series = parts[3]
            if series not in self.index.series_of(study):
                self._json(404, {"error": "序列不存在"})
                return
            if len(parts) == 5 and parts[4] == "instances":
                self._qido_instances(study, series, query)
                return
            if len(parts) == 6 and parts[4] == "instances":
                self._wado_instance(study, series, parts[5])
                return
        self._json(404, {"error": "端点未实现"})

    def _qido_series(self, study: str, query: dict[str, list[str]]) -> None:
        """QIDO-RS 序列查询，含 PS3.18 §8.9.5 的 ``limit`` / ``offset`` 分页。

        排序键固定为 (SeriesNumber, SeriesInstanceUID)：翻页时若按集合遍历
        顺序切片，同一条序列可能在两页里重复或丢失，替身必须保证分页窗口
        是稳定的。
        """
        requested = query.get("includefield", [])
        modality = query.get("Modality", [None])[0]
        body_part = query.get("BodyPartExamined", [None])[0]
        matched = []
        for series in self.index.series_of(study):
            ds = self.index.dataset(study, series)
            # 查询条件按完整数据集判定，再对回显字段做 includefield 过滤
            if modality and str(ds.get("Modality", "")) != modality:
                continue
            if body_part and str(ds.get("BodyPartExamined", "")) != body_part:
                continue
            matched.append((int(ds.get("SeriesNumber", 0) or 0), series, ds))
        matched.sort(key=lambda row: (row[0], row[1]))

        limit = int(query.get("limit", ["0"])[0] or 0)
        offset = int(query.get("offset", ["0"])[0] or 0)
        # limit<=0 时服务端自行决定页大小（PS3.18 §8.9.5），替身返回全部
        window = matched[offset : offset + limit] if limit > 0 else matched[offset:]
        out = [_filter_fields(ds, requested, SERIES_FIELDS) for _, _, ds in window]
        self._json(200, out)

    def _qido_instances(self, study: str, series: str, query: dict[str, list[str]]) -> None:
        requested = query.get("includefield", [])
        # PS3.18 §6.7.1.2：实例级响应的四个标识键（Study/Series/SOP InstanceUID
        # 与 InstanceNumber）是**必返**，不受 includefield 限制。替身照此实现，
        # 否则产品端「不请求就不回显」的假设会被替身掩盖掉。
        keywords = list(
            dict.fromkeys(list(INSTANCE_MANDATORY) + _wanted_keywords(requested, INSTANCE_FIELDS))
        )
        out = []
        for path in self.index.instances_of(study, series):
            ds = dcmread(path, stop_before_pixels=True)
            out.append(_filter_fields(ds, [], tuple(keywords)))
        self._json(200, out)

    def _wado_instance(self, study: str, series: str, instance: str) -> None:
        path = self.index.find_instance(study, series, instance)
        if path is None:
            self._json(404, {"error": "实例不存在"})
            return
        self._send(200, Path(path).read_bytes(), "application/dicom")

    # -- STOW-RS（写）----------------------------------------------------
    def do_POST(self) -> None:  # noqa: N802
        """STOW-RS：`POST /studies/{StudyInstanceUID}`（PS3.18 §10.5）。

        替身只记录并按预设状态码应答，不真的落库——但**记录发生在服务端**，
        因此「出站调用次数」是真实收发次数，而不是客户端自报。
        """
        if not self._authorized():
            self._json(401, {"error": "凭据位缺失或无效"})
            return
        parsed = urlparse(self.path)
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) != 2 or parts[0] != "studies":
            self._json(404, {"error": "仅实现 STOW-RS 写端点"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length)
        self.received.append(
            {
                "study_instance_uid": parts[1],
                "content_type": self.headers.get("Content-Type") or "",
                "body": body,
            }
        )
        code = int(self.stow_status)
        if 200 <= code < 300:
            self._json(code, {"00081199": {"vr": "SQ", "Value": []}})
        else:
            self._json(code, {"error": f"替身按预设返回 HTTP {code}"})


class DicomwebStub:
    """本机 DICOMweb 替身。用法：``with DicomwebStub() as stub: stub.base_url``。"""

    def __init__(
        self,
        samples_dir: Path | None = None,
        *,
        token: str = STUB_TOKEN,
        stow_status: int = 200,
        qido_status: int = 200,
        get_delay: float = 0.0,
    ) -> None:
        self.index = _Index(samples_dir or SAMPLES_DIR)
        self.token = token
        self.stow_status = stow_status
        self.qido_status = qido_status
        self.get_delay = get_delay
        #: 服务端收到的 STOW-RS 请求列表（契约测试断言出站次数与报文字段）
        self.received: list[dict] = []
        #: 服务端收到的读请求列表（断言翻页次数与 limit/offset 出参）
        self.get_requests: list[dict] = []
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> str:
        handler = type(
            "_BoundHandler",
            (_Handler,),
            {
                "index": self.index,
                "token": self.token,
                "stow_status": self.stow_status,
                "qido_status": self.qido_status,
                "get_delay": self.get_delay,
                "received": self.received,
                "get_requests": self.get_requests,
            },
        )
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    def __enter__(self) -> "DicomwebStub":
        self.base_url = self.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.stop()


__all__ = ["DicomwebStub", "SAMPLES_DIR", "STUB_TOKEN"]