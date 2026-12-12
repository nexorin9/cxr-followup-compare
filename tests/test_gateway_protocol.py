"""M7 OpenAI-compatible 协议兼容性与端点可替换。

本模块固化**单一协议面**这条不变量，分四组：

1. **协议变体兼容**：同一 ``POST /chat/completions``，报文形态不同的合规部署
   （content 拆内容块、多一堆厂商私有字段）都能按同一条解析路径吃下；
2. **四类响应语义**：结构化输出 / 超时 / 连接失败 / 非法 JSON——每一类都要
   归到确定的 ``error_kind``，且**不得推进任何业务状态**；
3. **业务层零厂商 SDK**：``src/cxrc/**`` 与 ``src/cxrc/compare``、``src/cxrc/state``
   全部源码按 AST 扫，不得 import 任何模型厂商 SDK 包，依赖清单同理；
4. **端点可替换**：**只改环境变量 ``MODEL_BASE_URL``**（端点、凭据位、模型名
   都跟着走），从院内端点切到云端端点，业务行为逐字段一致，只有端点主机名不同。

端点是本机 HTTP 协议替身（**测试数据层**）：产品代码走的是与真实部署完全相同
的出站路径、请求头与报文体；出站次数与请求体一律由服务端记录，不是客户端自报。
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import httpx
import pytest

from cxrc.compare.delta import FINDING_KEYS
from cxrc.config import load_config
from cxrc.gateway import (
    COMPLETIONS_PATH,
    ERROR_PROTOCOL,
    ERROR_TIMEOUT,
    ERROR_UNREACHABLE,
    PROTOCOL,
    ModelGateway,
)

from protocol_stub import (
    ALT_DESCRIPTION,
    ALT_PROBABILITIES,
    HTML_ERROR_BODY,
    STUB_TOKEN,
    ProtocolStub,
)

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
PACKAGE_DIR = SRC_DIR / "cxrc"

NOW_B64 = "bm93LWJyYW1lLXByb3RvY29s"  # 占位图像字节，非真实影像
PRIOR_B64 = "cHJpb3ItZnJhbWUtcHJvdG9jb2w="

#: 本机（Windows）可能设有系统级代理：httpx 在 trust_env=True 时会经
#: ``urllib.getproxies()`` 读到它。此时「端点直接断开」会被代理翻译成一个
#: HTTP 502 错误页，客户端根本看不到传输层失败——验的就不是本产品的分类逻辑。
#: 所以测试注入自己的直连客户端：请求头、报文、超时语义与产品自建客户端完全一致，
#: 只关掉「继承环境代理」这一项。产品代码本身不因此改动。
_OPEN_CLIENTS: list[httpx.Client] = []


@pytest.fixture(autouse=True)
def _close_injected_clients():
    yield
    while _OPEN_CLIENTS:
        _OPEN_CLIENTS.pop().close()


def _direct_client(base_url: str, api_key: str, timeout: float) -> httpx.Client:
    client = httpx.Client(
        base_url=base_url.rstrip("/"),
        timeout=timeout,
        trust_env=False,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )
    _OPEN_CLIENTS.append(client)
    return client


def _gateway(base_url: str, *, api_key: str = STUB_TOKEN, model: str = "protocol-stub-model", **kwargs) -> ModelGateway:
    kwargs.setdefault("sleep", lambda _seconds: None)  # 退避不真的睡
    kwargs.setdefault("backoff_base", 0.0)
    kwargs.setdefault("backoff_min", 0.0)
    kwargs.setdefault("backoff_max", 0.0)
    return ModelGateway(base_url, api_key, model, **kwargs)


def _direct_gateway(base_url: str, *, api_key: str = STUB_TOKEN, model: str = "protocol-stub-model", **kwargs) -> ModelGateway:
    """同上，但注入一个 ``trust_env=False`` 的客户端。

    报文、请求头、超时语义与产品自建客户端完全一致；只有「继承系统代理」被关掉。
    用于必须看到**真传输层异常**的那几条（连接失败 / 超时）——否则本机的
    代理会把它们统一翻译成 HTTP 502 错误页，验到的就不是产品的分类逻辑了。
    """
    client = _direct_client(base_url, api_key, float(kwargs.get("timeout", 30.0)))
    kwargs.setdefault("sleep", lambda _seconds: None)
    kwargs.setdefault("backoff_base", 0.0)
    kwargs.setdefault("backoff_min", 0.0)
    kwargs.setdefault("backoff_max", 0.0)
    return ModelGateway(base_url, api_key, model, client=client, **kwargs)


def _describe(gateway: ModelGateway, **kwargs):
    kwargs.setdefault("now_image_b64", NOW_B64)
    kwargs.setdefault("prior_image_b64", PRIOR_B64)
    kwargs.setdefault("accession_no", "EX-SAMPLE-0490")
    kwargs.setdefault("item_id", "item-protocol-0490")
    kwargs.setdefault("idempotency_key", "idem-protocol-0490")
    return gateway.describe_findings(**kwargs)


def _python_sources() -> list[Path]:
    return sorted(p for p in PACKAGE_DIR.rglob("*.py") if "__pycache__" not in p.parts)


def _imported_roots(path: Path) -> set[str]:
    """一个源码文件里 import 到的全部顶层包名（含 ``from x.y import z``）。"""
    roots: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                roots.add(node.module.split(".", 1)[0])
    return roots


# ---------------------------------------------------------------------------
# 1. 协议变体兼容：同一套解析路径吃下不同部署的合规报文
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["ok", "content_blocks", "vendor_extras"])
def test_compliant_wire_variants_parse_identically(mode: str) -> None:
    """三类合规报文变体解析结果逐字段一致，且只发一次出站。"""
    with ProtocolStub(mode=mode) as stub:
        with _gateway(stub.base_url, max_attempts=3) as gateway:
            result = _describe(gateway)

    assert result.ok is True, f"{mode} 应解析成功，实际 error_kind={result.meta.error_kind}"
    assert result.error == ""
    assert tuple(result.probabilities) == FINDING_KEYS
    assert result.probabilities == ALT_PROBABILITIES
    assert result.description == ALT_DESCRIPTION
    assert result.meta.attempts == 1  # 合规变体不触发重试
    assert (result.meta.prompt_tokens, result.meta.completion_tokens) == (900, 120)
    assert result.meta.total_tokens == 1020  # 厂商私有字段不干扰 usage 解析
    assert result.meta.protocol == PROTOCOL
    assert len(stub.received) == 1  # 服务端实收次数

    # 出站报文形状在三种变体下一致：走的是同一条协议路径
    body = json.loads(stub.last_request()["body"])
    assert body["response_format"] == {"type": "json_object"}
    assert body["temperature"] == 0.0
    assert stub.last_request()["path"] == COMPLETIONS_PATH


# ---------------------------------------------------------------------------
# 2. 四类响应语义
# ---------------------------------------------------------------------------


def test_semantic_1_structured_output_is_accepted() -> None:
    """语义一：结构化输出通过——18 类锚点齐全、描述文本可用、元数据完整。"""
    with ProtocolStub() as stub:
        with _gateway(stub.base_url, max_attempts=3) as gateway:
            result = _describe(gateway)

    assert result.ok is True
    assert result.meta.error_kind == ""
    assert result.meta.status == "ok"
    assert len(result.probabilities) == 18 == len(FINDING_KEYS)
    assert result.description


@pytest.mark.parametrize(
    ("mode", "expected_kind", "attempts"),
    [
        ("invalid_json_body", ERROR_PROTOCOL, 3),
        ("empty_choices", ERROR_PROTOCOL, 3),
        ("null_content", ERROR_PROTOCOL, 3),
    ],
)
def test_semantic_2_invalid_json_is_classified_not_raised(
    mode: str, expected_kind: str, attempts: int
) -> None:
    """语义二：非法 JSON / 不合规报文 → 归类为协议错误，**不抛异常、不静默兜底**。

    返回体永远是一个对象：``ok=False``、概率为空、描述为空，调用方据此退回
    确定性结论。**不得**把不合规响应凑成一份概率向量。
    """
    with ProtocolStub(mode=mode) as stub:
        with _gateway(stub.base_url, max_attempts=attempts) as gateway:
            result = _describe(gateway)

    assert result.ok is False
    assert result.meta.error_kind == expected_kind
    assert result.meta.status == "error"
    assert result.probabilities == {} and result.description == ""
    assert result.error  # 机器可读分类之外，还留一句人读的错误文本
    assert result.meta.attempts == attempts  # 协议类属可重试，有界不无限
    assert len(stub.received) == attempts


def test_semantic_2_invalid_json_body_is_really_non_json() -> None:
    """替身回的是真 HTML 错误页：这条分支验的是**线上真会遇到的代理错误页**。"""
    with ProtocolStub(mode="invalid_json_body") as stub:
        with _gateway(stub.base_url, max_attempts=1) as gateway:
            result = _describe(gateway)
        sent = stub.last_request()

    assert sent["mode"] == "invalid_json_body"
    assert HTML_ERROR_BODY.startswith("<html>")
    assert result.ok is False and result.meta.error_kind == ERROR_PROTOCOL


def test_semantic_3_timeout_is_classified_and_retried() -> None:
    """语义三：超时 → ``timeout``。触发的是真的 ``httpx.ReadTimeout``。

    端点把响应推迟到客户端超时之后，不是 mock 出来的异常对象。
    """
    with ProtocolStub(delay_seconds=0.6) as stub:
        with _direct_gateway(stub.base_url, max_attempts=2, timeout=0.15) as gateway:
            result = _describe(gateway)

    assert result.ok is False
    assert result.meta.error_kind == ERROR_TIMEOUT
    assert result.meta.attempts == 2
    assert result.probabilities == {} and result.description == ""
    assert len(stub.received) == 2  # 服务端实收：有界重试


def test_semantic_4_connection_failure_is_classified_and_retried() -> None:
    """语义四：连接失败 → ``unreachable``。

    端点收下请求立刻断开，触发的是真的传输层异常（``RemoteProtocolError``
    落在 ``httpx.HTTPError`` 分支），不是注入的假异常。
    """
    with ProtocolStub(mode="drop_connection") as stub:
        with _direct_gateway(stub.base_url, max_attempts=3) as gateway:
            result = _describe(gateway)

    assert result.ok is False
    assert result.meta.error_kind == ERROR_UNREACHABLE
    assert result.meta.attempts == 3  # 有界：不多敲一次
    assert result.probabilities == {} and result.description == ""
    assert result.error
    assert len(stub.received) == 3  # 服务端实收


def test_four_semantics_share_one_result_shape() -> None:
    """四类语义共用同一个返回类型——业务层只有一条分支要写。"""
    shapes: list[tuple[bool, dict[str, float], str]] = []
    plans = [
        ("ok", 1, 30.0),
        ("invalid_json_body", 1, 30.0),
        ("drop_connection", 2, 30.0),
    ]
    for mode, attempts, timeout in plans:
        with ProtocolStub(mode=mode, delay_seconds=0.0) as stub:
            with _direct_gateway(stub.base_url, max_attempts=attempts, timeout=timeout) as gateway:
                result = _describe(gateway)
        shapes.append((result.ok, dict(result.probabilities), result.description))

    with ProtocolStub(delay_seconds=0.6) as stub:
        with _direct_gateway(stub.base_url, max_attempts=1, timeout=0.15) as gateway:
            timed_out = _describe(gateway)
    shapes.append((timed_out.ok, dict(timed_out.probabilities), timed_out.description))

    for ok, probabilities, description in shapes:
        assert isinstance(ok, bool)
        assert isinstance(probabilities, dict)
        assert isinstance(description, str)
    assert [shape[0] for shape in shapes] == [True, False, False, False]
    # 三条失败路径都交出同一个「空结果」形状，业务层可无差别退回确定性结论
    for ok, probabilities, description in shapes[1:]:
        assert ok is False and probabilities == {} and description == ""


# ---------------------------------------------------------------------------
# 3. 业务层不引入任何厂商 SDK
# ---------------------------------------------------------------------------

#: 模型厂商 / 编排框架 SDK 的顶层包名。产品代码一律只发 OpenAI-compatible 报文。
VENDOR_SDK_ROOTS = frozenset(
    {
        "anthropic",
        "cohere",
        "dashscope",
        "google",
        "groq",
        "litellm",
        "llama_cpp",
        "mistralai",
        "ollama",
        "openai",
        "together",
        "transformers",
        "vllm",
        "zhipuai",
    }
)


def test_business_layer_imports_no_vendor_sdk() -> None:
    """按 AST 扫全包源码：任何厂商 SDK 的 import 都直接让本测试失败。"""
    sources = _python_sources()
    assert len(sources) > 20, "源码清单异常，扫描可能没生效"
    offenders: list[str] = []
    for path in sources:
        for root in _imported_roots(path):
            if root in VENDOR_SDK_ROOTS:
                offenders.append(f"{path.relative_to(SRC_DIR)}: {root}")
    assert offenders == [], f"业务层不得 import 厂商 SDK：{offenders}"


def test_compare_and_state_layers_import_no_vendor_sdk() -> None:
    """判定层与状态层同样干净——它们离模型最远，也最不该知道厂商。"""
    for layer in ("compare", "state"):
        layer_dir = PACKAGE_DIR / layer
        files = sorted(layer_dir.rglob("*.py"))
        assert files, f"{layer} 层源码缺失"
        for path in files:
            assert not (_imported_roots(path) & VENDOR_SDK_ROOTS), path


def test_requirements_pin_no_vendor_sdk() -> None:
    """依赖清单里也没有厂商 SDK：出站只依赖一个 HTTP 客户端。"""
    text = (SRC_DIR.parent / "requirements.txt").read_text(encoding="utf-8").lower()
    for root in VENDOR_SDK_ROOTS:
        assert root not in text, f"requirements.txt 不应出现 {root}"
    assert "httpx" in text  # 唯一出站 HTTP 客户端
    # 传输层与参数校验的第三方包不算厂商 SDK
    for allowed in ("fastapi", "uvicorn", "pydicom", "highdicom", "numpy", "httpx", "pillow"):
        assert allowed in text


def test_gateway_module_uses_only_httpx_for_outbound() -> None:
    """网关模块的第三方依赖只有 httpx；报文构造与解析全靠标准库。"""
    gateway_file = PACKAGE_DIR / "gateway" / "model.py"
    roots = _imported_roots(gateway_file)
    third_party = {r for r in roots if r in {"httpx", "numpy", "pydicom", "highdicom", "fastapi"}}
    assert third_party == {"httpx"}


# ---------------------------------------------------------------------------
# 4. 端点可替换：只改 MODEL_BASE_URL
# ---------------------------------------------------------------------------


def test_switching_only_model_base_url_keeps_behavior_identical(full_env) -> None:
    """只改 ``MODEL_BASE_URL`` 即可换端点，业务行为逐字段一致。

    这里刻意用**两个协议变体不同的端点**（一个标准、一个 content 拆块）冒充
    「院内端点 / 云端端点」：只切端点与凭据位，业务侧看到的概率向量、描述、
    状态、协议标识、usage 口径必须完全一致，唯一变化的是审计里的端点主机名。
    """
    env = dict(full_env)

    with ProtocolStub() as intranet_stub:
        env["MODEL_BASE_URL"] = intranet_stub.base_url
        env["MODEL_API_KEY"] = STUB_TOKEN
        env["MODEL_NAME"] = "hospital-vlm-internal"
        intranet_config = load_config(env)
        with ModelGateway.from_config(
            intranet_config, sleep=lambda _s: None, backoff_base=0.0, backoff_min=0.0, backoff_max=0.0
        ) as gateway:
            intranet = _describe(gateway)
        intranet_audit = json.loads(intranet_stub.last_request()["body"].decode("utf-8"))

    with ProtocolStub(mode="content_blocks") as cloud_stub:
        env["MODEL_BASE_URL"] = cloud_stub.base_url
        env["MODEL_API_KEY"] = STUB_TOKEN
        env["MODEL_NAME"] = "cloud-vlm"
        cloud_config = load_config(env)
        with ModelGateway.from_config(
            cloud_config, sleep=lambda _s: None, backoff_base=0.0, backoff_min=0.0, backoff_max=0.0
        ) as gateway:
            cloud = _describe(gateway)

    # 端点、凭据位、模型名全部来自环境变量；业务侧结果一致
    assert intranet_config.model_base_url != cloud_config.model_base_url
    assert intranet.ok is True and cloud.ok is True
    assert intranet.probabilities == cloud.probabilities == ALT_PROBABILITIES
    assert intranet.description == cloud.description == ALT_DESCRIPTION
    assert intranet.meta.status == cloud.meta.status == "ok"
    assert intranet.meta.error_kind == cloud.meta.error_kind == ""
    assert intranet.meta.attempts == cloud.meta.attempts == 1
    assert intranet.meta.total_tokens == cloud.meta.total_tokens == 1020
    assert intranet.meta.protocol == cloud.meta.protocol == PROTOCOL
    assert intranet.meta.api_key_masked == cloud.meta.api_key_masked

    # 唯一差异：端点主机名（审计只留主机名，不留路径）
    assert intranet.meta.endpoint_host != cloud.meta.endpoint_host
    assert intranet.meta.endpoint_host == intranet_config.model_base_url.split("//", 1)[1].split("/", 1)[0]
    assert cloud.meta.endpoint_host == cloud_config.model_base_url.split("//", 1)[1].split("/", 1)[0]
    assert "/" not in intranet.meta.endpoint_host and "/" not in cloud.meta.endpoint_host

    # 出站报文除模型名与内容块形态外保持同一协议形状
    assert intranet_audit["model"] == "hospital-vlm-internal"
    assert intranet_audit["response_format"] == {"type": "json_object"}
    assert cloud_stub.last_request()["path"] == COMPLETIONS_PATH


def test_endpoint_switch_does_not_leak_credentials_between_endpoints(full_env) -> None:
    """换端点时凭据位跟着走：新端点只见到新端点的 Key，审计里也只有掩码前缀。"""
    env = dict(full_env)

    # 先只换端点、不换凭据位：A 端点的 Key 敲 B 端点，必须被拒
    with ProtocolStub(token="endpoint-a-key-aaaa") as endpoint_a:
        with ProtocolStub(token="endpoint-b-key-bbbb") as endpoint_b:
            env.update(MODEL_BASE_URL=endpoint_a.base_url, MODEL_NAME="endpoint-a")
            env["MODEL_API_KEY"] = "endpoint-b-key-bbbb"
            with ModelGateway.from_config(load_config(env), sleep=lambda _s: None) as gateway:
                denied = _describe(gateway)

            assert denied.ok is False  # 拿 B 的 Key 敲 A，必须被拒且不得重试到成功
            assert endpoint_a.received[0]["authorized"] is False
            assert endpoint_b.received == []  # 请求根本没被转投到别的端点

            # 再把凭据位一并换成 B 的：同一份业务代码，同一个调用方式，通了
            env.update(MODEL_BASE_URL=endpoint_b.base_url, MODEL_NAME="endpoint-b")
            with ModelGateway.from_config(load_config(env), sleep=lambda _s: None) as gateway:
                accepted = _describe(gateway)

    assert accepted.ok is True
    assert endpoint_b.received[0]["authorized"] is True
    assert endpoint_a.received[0]["authorized"] is False  # A 端点没有见过 B 的凭据
    assert accepted.meta.endpoint_host == ":".join(str(p) for p in endpoint_b.host_port)
    assert accepted.meta.api_key_masked.startswith("endp")
    assert "endpoint-b-key-bbbb" not in accepted.meta.api_key_masked
    assert accepted.meta.api_key_masked not in env["MODEL_API_KEY"]  # 掩码不等于明文