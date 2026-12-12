"""OpenAI-compatible 模型端点替身（**测试数据层**）。

只实现本项目用到的最小面：`POST /chat/completions`，校验
``Authorization: Bearer <token>``，按配置返回下列几种形态之一——

- ``mode="ok"``       合规结构化输出（18 类概率 + 一句描述）
- ``mode="missing"``  概率向量缺 3 类征象（结构化校验必须拒收）
- ``mode="schema"``   content 不是 JSON
- ``mode="http_503"`` 服务端错误（可重试的 HTTP 分支）
- ``mode="per_case"`` 按请求体里的 ``bench-NNN`` 标记逐例返回，见
  :data:`UNPARSABLE_SENTINEL`

服务端把每次收到的请求追加进 ``received``，因此**出站调用次数由服务端记录**，
不是客户端自报。``delay_seconds`` 用于把响应推迟到客户端超时之后，
触发的是真的 ``httpx.ReadTimeout``，不是 mock 出来的异常。

**这不是产品边界**：产品代码走的是与真实部署完全相同的出站路径、请求头与
报文体；本替身只是把端点换到本机。
"""

from __future__ import annotations

import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

#: 替身要求的凭据。真跑时这一位来自环境变量 MODEL_API_KEY。
STUB_TOKEN = "stub-model-key-not-echoed"

#: 合规响应里 18 类概率的固定取值，便于断言「确实按同一把尺子解析回来」
SAMPLE_PROBABILITIES: dict[str, float] = {
    "atelectasis": 0.02,
    "cardiomegaly": 0.11,
    "consolidation": 0.03,
    "edema": 0.01,
    "effusion": 0.04,
    "emphysema": 0.06,
    "enlarged_cardiomediastinum": 0.02,
    "fibrosis": 0.09,
    "fracture": 0.01,
    "hernia": 0.01,
    "infiltration": 0.05,
    "lung_lesion": 0.02,
    "lung_opacity": 0.07,
    "mass": 0.01,
    "nodule": 0.03,
    "pleural_thickening": 0.04,
    "pneumonia": 0.02,
    "pneumothorax": 0.01,
}

SAMPLE_DESCRIPTION = "右下肺纹理较历史帧增粗，心影大小未见明显变化，请由医师复核。"

#: 结构化输出缺这几类，用来验证「锚点不完整 → 拒收 → 退回确定性结论」
MISSING_KEYS = ("edema", "hernia", "pneumothorax")

#: ``mode="per_case"`` 的值取到这个记号时，返回的不是结构化对象（走拒收分支）。
UNPARSABLE_SENTINEL = "__UNPARSABLE__"

#: 逐例路由用的标记，直接在请求体原文里扫（测试替身，不解析报文体）
CASE_MARKER_PATTERN = re.compile(r"bench-\d{3}")


def case_marker_of(raw: bytes) -> str:
    """从请求体原文里取出 ``bench-NNN`` 标记，取不到返回空串。"""
    found = CASE_MARKER_PATTERN.search(raw.decode("utf-8", errors="ignore"))
    return found.group(0) if found else ""


def _content_payload(mode: str) -> str:
    """按模式拼出 ``choices[0].message.content`` 的文本。"""
    if mode == "missing":
        probabilities = {
            k: v for k, v in SAMPLE_PROBABILITIES.items() if k not in MISSING_KEYS
        }
        return json.dumps({"probabilities": probabilities, "description": "缺锚点样例"})
    if mode == "ok":
        return json.dumps(
            {"probabilities": SAMPLE_PROBABILITIES, "description": SAMPLE_DESCRIPTION},
            ensure_ascii=False,
        )
    raise ValueError(f"未知模式：{mode}")


def _response_body(mode: str) -> dict:
    """OpenAI-compatible 响应体（``usage`` 三项齐全）。"""
    if mode == "schema":
        content = "这不是 JSON，只是一段说明文字。"
    else:
        content = _content_payload(mode)
    return {
        "id": "chatcmpl-stub-0001",
        "object": "chat.completion",
        "model": "stub-model",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
            }
        ],
        "usage": {"prompt_tokens": 812, "completion_tokens": 143, "total_tokens": 955},
    }


class _Handler(BaseHTTPRequestHandler):
    """请求处理。类属性由 :class:`ModelStub` 在绑定子类上覆盖。"""

    protocol_version = "HTTP/1.1"
    token = STUB_TOKEN
    mode = "ok"
    delay_seconds = 0.0
    #: ``mode="per_case"`` 时按 ``bench-NNN`` 查描述文本
    case_descriptions: dict[str, str] = {}
    received: list[dict]

    def log_message(self, *args) -> None:  # 替身不刷测试日志
        return

    def _authorized(self) -> bool:
        return self.headers.get("Authorization", "") == f"Bearer {self.token}"

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length", "0"))
        return self.rfile.read(length) if length else b""

    def do_POST(self) -> None:  # noqa: N802  (BaseHTTPRequestHandler 约定)
        raw = self._read_body()
        if self.path != "/chat/completions":
            self._send_json(404, {"error": {"message": f"未知路径 {self.path}"}})
            return
        if not self._authorized():
            # 凭据位不对：显式 401，且客户端不得重试到成功
            self.received.append(
                {"path": self.path, "authorized": False, "body": raw, "mode": "unauthorized"}
            )
            self._send_json(401, {"error": {"message": "凭据位无效"}})
            return
        self.received.append(
            {"path": self.path, "authorized": True, "body": raw, "mode": self.mode}
        )
        if self.mode == "http_503":
            self._send_json(503, {"error": {"message": "上游模型繁忙"}})
            return
        if self.delay_seconds:
            time.sleep(self.delay_seconds)  # 触发真的客户端超时
        if self.mode == "per_case":
            body = self._per_case_body(raw)
            if body is None:
                self._send_json(400, {"error": {"message": "请求体里没有 bench-NNN 标记"}})
                return
            self._send_json(200, body)
            return
        self._send_json(200, _response_body(self.mode))

    def _per_case_body(self, raw: bytes) -> dict | None:
        """按 ``bench-NNN`` 逐例返回。标记不认识时返回 ``None``（由调用方回 400）。

        取值 :data:`UNPARSABLE_SENTINEL` 时返回非 JSON 文本，用来验证
        「模型返回不可解析」这一分支在出站协议上真实可达。
        """
        marker = case_marker_of(raw)
        if not marker or marker not in self.case_descriptions:
            return None
        description = self.case_descriptions[marker]
        content = (
            "这不是 JSON，只是一段说明文字。"
            if description == UNPARSABLE_SENTINEL
            else json.dumps(
                {
                    "probabilities": SAMPLE_PROBABILITIES,
                    "description": description,
                },
                ensure_ascii=False,
            )
        )
        return {
            "id": f"chatcmpl-stub-{marker}",
            "object": "chat.completion",
            "model": "stub-model",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": content},
                }
            ],
            "usage": {
                "prompt_tokens": 812,
                "completion_tokens": 143,
                "total_tokens": 955,
            },
        }


class ModelStub:
    """本机 HTTP 模型端点。用法::

        with ModelStub() as stub:
            ...  # stub.base_url / stub.received
    """

    def __init__(
        self,
        *,
        mode: str = "ok",
        token: str = STUB_TOKEN,
        delay_seconds: float = 0.0,
        case_descriptions: dict[str, str] | None = None,
    ) -> None:
        self.handler = type(
            "_BoundHandler",
            (_Handler,),
            {
                "mode": mode,
                "token": token,
                "delay_seconds": delay_seconds,
                "case_descriptions": dict(case_descriptions or {}),
                "received": [],
            },
        )
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self.handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def received(self) -> list[dict]:
        """服务端实收的请求（出站次数以此为准）。"""
        return self.handler.received  # type: ignore[attr-defined]

    @property
    def base_url(self) -> str:
        host, port = self.server.server_address[:2]
        return f"http://{host}:{port}"

    def __enter__(self) -> "ModelStub":
        self.thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def last_request(self) -> dict:
        assert self.received, "替身没有收到任何请求"
        return self.received[-1]


__all__ = [
    "CASE_MARKER_PATTERN",
    "MISSING_KEYS",
    "SAMPLE_DESCRIPTION",
    "SAMPLE_PROBABILITIES",
    "STUB_TOKEN",
    "UNPARSABLE_SENTINEL",
    "ModelStub",
    "case_marker_of",
]