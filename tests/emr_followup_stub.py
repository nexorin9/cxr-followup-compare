"""随访文档端点的**真实 HTTP 替身**：起一条本地 socket，收真 POST。

为什么不用 mock：出站次数是本轮最要紧的可核对证据——「401/403/400 恰好
一次出站、5xx 才退避重发」这条纪律，只有在**对端真的数过请求**时才算数。
客户端自报 ``attempts`` 是自证，说服力为零。因此这里用
:class:`http.server.ThreadingHTTPServer` 起真连接，请求计数在
``do_POST`` 里累加，测试直接断言 ``stub.received`` 的长度。

**替身不是产品的默认对端**：真实部署的端点来自环境变量
``EMR_FOLLOWUP_DOC_BASE_URL``，本模块只在 ``tests/`` 下出现。
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

#: 替身认的凭据。真实凭据位永远是环境变量，这里是测试常量。
STUB_TOKEN = "stub-followup-token"

#: 替身认的报文路径，与 ``cxrc.writeback.followup.FOLLOWUP_DOC_PATH`` 一致。
STUB_PATH = "/api/followup/documents"


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    # 复用到所属 server 实例
    @property
    def stub(self) -> "EmrFollowupStub":
        return self.server.stub  # type: ignore[attr-defined]

    def log_message(self, *args: Any) -> None:  # noqa: D102 - 静默，避免污染测试输出
        return

    def _authorized(self) -> bool:
        return self.headers.get("Authorization") == f"Bearer {STUB_TOKEN}"

    def _reply(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler 约定
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        try:
            body = json.loads(raw.decode("utf-8")) if raw else {}
        except (UnicodeDecodeError, json.JSONDecodeError):
            body = {"_raw": raw.decode("utf-8", "replace")}
        # 计数在**对端侧**完成，与客户端是否声称重试无关
        self.stub.received.append(
            {
                "path": self.path,
                "headers": dict(self.headers.items()),
                "body": body,
                "raw": raw.decode("utf-8", "replace"),
            }
        )

        if self.path.rstrip("/") != STUB_PATH.rstrip("/"):
            self._reply(404, {"message": "端点不存在", "path": self.path})
            return
        if not self._authorized():
            self._reply(401, {"message": "凭据无效或已过期"})
            return
        if not body.get("idempotency_key"):
            self._reply(400, {"message": "缺少幂等键，拒绝受理"})
            return

        status = self.stub.status
        if 500 <= status < 600:
            self._reply(status, {"message": "随访文档服务内部错误，请稍后重试"})
            return
        if status >= 400:
            self._reply(status, {"message": self.stub.reject_message})
            return
        self._reply(status, {"message": "随访文档已受理", "document_id": "doc-0001"})


class EmrFollowupStub:
    """随访文档端点替身。

    - ``status``：下一次响应要返回的 HTTP 状态码（可逐次改，测重试序列）；
    - ``received``：**对端收到的**请求列表，出站次数断言就看它；
    - ``reject_message``：4xx 时对端回的原文，排障时界面要显示的那一句。
    """

    def __init__(
        self,
        *,
        token: str = STUB_TOKEN,
        status: int = 200,
        reject_message: str = "随访文档字段校验未通过",
    ) -> None:
        self._token = token
        self.status = status
        self.reject_message = reject_message
        self.received: list[dict[str, Any]] = []
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> str:
        """后台起服务，返回 base URL（形如 ``http://127.0.0.1:<port>``）。"""
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._server.stub = self  # type: ignore[attr-defined]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def __enter__(self) -> "EmrFollowupStub":
        self.base_url = self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.stop()


__all__ = ["STUB_PATH", "STUB_TOKEN", "EmrFollowupStub"]