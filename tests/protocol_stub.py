"""OpenAI-compatible **协议兼容**测试替身（**测试数据层**）。

与 :mod:`model_stub` 的分工不同：

- :mod:`model_stub` 验的是**业务语义**（18 类锚点、usage、降级）；
- 本模块验的是**协议线上的字节**：同一个 ``POST /chat/completions``，不同
  部署（院内部署 / 云端端点 / 网关代理）会返回**不完全一样但都合规**的报文，
  客户端必须都能按同一套解析路径吃下；遇到不合规的则必须**归到确定的失败分类**，
  而不是抛异常或静默兜底。

因此这里的替身刻意覆盖「报文变体」而非「业务变体」：

======================  =========================================  ==========================
mode                    线上形态                                     产品侧应得
======================  =========================================  ==========================
``ok``                  标准 ``choices[0].message.content`` 字符串  ``ok=True``
``content_blocks``      content 拆成内容块数组（部分部署这么发）      ``ok=True``
``vendor_extras``       多一堆厂商私有字段 + usage 带 cached_tokens  ``ok=True``
``invalid_json_body``   HTTP 200 但响应体不是 JSON（代理错误页）      ``error_kind=protocol_invalid``
``empty_choices``       ``choices: []``                              ``error_kind=protocol_invalid``
``null_content``        ``message.content = null``                    ``error_kind=protocol_invalid``
``drop_connection``     收下请求立刻断开（传输层失败）                ``error_kind=unreachable``
``slow``                把响应推迟到客户端超时之后                    ``error_kind=timeout``
======================  =========================================  ==========================

**这不是产品边界**：产品代码走的是与真实部署完全相同的出站路径、请求头与报文
体；本替身只是把端点换到本机。``drop_connection`` 与 ``slow`` 触发的是真的
``httpx`` 传输层异常（``RemoteProtocolError`` / ``ReadTimeout``），不是 mock
出来的异常对象。
"""

from __future__ import annotations

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

#: 替身要求的凭据。真跑时这一位来自环境变量 ``MODEL_API_KEY``。
STUB_TOKEN = "stub-protocol-key-not-echoed"

#: 合规响应里 18 类概率的固定取值。刻意与 :mod:`model_stub` 的取值**不同**，
#: 这样「换端点行为一致」只能靠解析成功 + 向量等值证明，靠不了常量巧合。
ALT_PROBABILITIES: dict[str, float] = {
    "atelectasis": 0.05,
    "cardiomegaly": 0.15,
    "consolidation": 0.02,
    "edema": 0.03,
    "effusion": 0.02,
    "emphysema": 0.10,
    "enlarged_cardiomediastinum": 0.01,
    "fibrosis": 0.04,
    "fracture": 0.02,
    "hernia": 0.00,
    "infiltration": 0.08,
    "lung_lesion": 0.01,
    "lung_opacity": 0.12,
    "mass": 0.00,
    "nodule": 0.01,
    "pleural_thickening": 0.06,
    "pneumonia": 0.01,
    "pneumothorax": 0.00,
}

ALT_DESCRIPTION = "本次帧右下肺区密度较历史帧略有上升，心影轮廓未见改变，请医师复核。"

#: 代理 / 网关在出错时常见的非 JSON 响应体
HTML_ERROR_BODY = "<html><head><title>502 Bad Gateway</title></head><body>upstream closed</body></html>"


def _structured_text() -> str:
    return json.dumps(
        {"probabilities": ALT_PROBABILITIES, "description": ALT_DESCRIPTION},
        ensure_ascii=False,
    )


def _envelope(content: object, *, model: str = "protocol-stub-model") -> dict:
    """套一层 OpenAI-compatible 信封。``content`` 允许是字符串或内容块数组。"""
    return {
        "id": "chatcmpl-protocol-0001",
        "object": "chat.completion",
        "created": 1767225600,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "logprobs": None,
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 900,
            "completion_tokens": 120,
            "total_tokens": 1020,
            "completion_tokens_details": {"reasoning_tokens": 0},
        },
    }


class _Handler(BaseHTTPRequestHandler):
    """协议变体请求处理。类属性由 :class:`ProtocolStub` 在绑定子类上覆盖。"""

    protocol_version = "HTTP/1.1"
    token = STUB_TOKEN
    mode = "ok"
    delay_seconds = 0.0
    received: list[dict]

    def log_message(self, *args) -> None:  # 替身不刷测试日志
        return

    def _send_raw(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: dict) -> None:
        self._send_raw(status, "application/json; charset=utf-8", json.dumps(payload, ensure_ascii=False).encode("utf-8"))

    def do_POST(self) -> None:  # noqa: N802  (BaseHTTPRequestHandler 约定)
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b""
        authorized = self.headers.get("Authorization", "") == f"Bearer {self.token}"
        self.received.append(
            {
                "path": self.path,
                "authorized": authorized,
                "body": raw,
                "mode": self.mode,
                "model_header": self.headers.get("Content-Type", ""),
            }
        )

        if self.path != "/chat/completions":
            self._send_json(404, {"error": {"message": f"未知路径 {self.path}"}})
            return
        if not authorized:
            # 凭据位不对：显式 401，且客户端不得重试到成功
            self._send_json(401, {"error": {"message": "凭据位无效"}})
            return

        if self.mode == "drop_connection":
            # 收下请求立刻在传输层断开，一个字节都不回：客户端侧就是真的连接失败
            # （代理在上游崩掉时的典型行为），不是 mock 出来的异常对象。
            self.close_connection = True
            try:
                self.connection.shutdown(socket.SHUT_RDWR)
            except OSError:  # 客户端可能已先断开
                pass
            return
        if self.delay_seconds:
            time.sleep(self.delay_seconds)  # 触发真的客户端超时
        if self.mode == "invalid_json_body":
            self._send_raw(200, "text/html; charset=utf-8", HTML_ERROR_BODY.encode("utf-8"))
            return
        if self.mode == "empty_choices":
            self._send_json(200, {"id": "chatcmpl-protocol-0001", "object": "chat.completion", "choices": []})
            return
        if self.mode == "null_content":
            self._send_json(200, _envelope(None))
            return
        if self.mode == "content_blocks":
            text = _structured_text()
            self._send_json(
                200,
                _envelope([{"type": "text", "text": text[: len(text) // 2]}, {"type": "text", "text": text[len(text) // 2 :]}]),
            )
            return
        if self.mode == "vendor_extras":
            payload = _envelope(_structured_text())
            payload.update(
                {
                    "system_fingerprint": "fp_zz10xy",
                    "service_tier": "default",
                    "object": "chat.completion",
                }
            )
            payload["usage"].update({"prompt_tokens_details": {"cached_tokens": 512}})
            payload["choices"][0]["vendor_extra"] = {"ignored": True}
            self._send_json(200, payload)
            return
        self._send_json(200, _envelope(_structured_text()))


class ProtocolStub:
    """本机协议变体模型端点。用法::

        with ProtocolStub(mode="content_blocks") as stub:
            ...  # stub.base_url / stub.received
    """

    def __init__(
        self,
        *,
        mode: str = "ok",
        token: str = STUB_TOKEN,
        delay_seconds: float = 0.0,
    ) -> None:
        self.handler = type(
            "_BoundHandler",
            (_Handler,),
            {"mode": mode, "token": token, "delay_seconds": delay_seconds, "received": []},
        )
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self.handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def received(self) -> list[dict]:
        """服务端实收的请求（出站次数以此为准，不是客户端自报）。"""
        return self.handler.received  # type: ignore[attr-defined]

    @property
    def host_port(self) -> tuple[str, int]:
        host, port = self.server.server_address[:2]
        return str(host), int(port)

    @property
    def base_url(self) -> str:
        host, port = self.host_port
        return f"http://{host}:{port}"

    def __enter__(self) -> "ProtocolStub":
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
    "ALT_DESCRIPTION",
    "ALT_PROBABILITIES",
    "HTML_ERROR_BODY",
    "STUB_TOKEN",
    "ProtocolStub",
]