"""对比工具的入参 / 返回值契约（``agent/tools.py`` 的前置层）。

参考产品把每个工具的入参写成一张 pydantic 表，并挂在 ``args_schema`` 上：

    class DicomProcessorInput(BaseModel):
        dicom_path: str = Field(..., description="Path to the DICOM file")
        window_center: Optional[float] = Field(None, description="...")
        window_width: Optional[float] = Field(None, description="...")

    class DicomProcessorTool(BaseTool):
        name: str = "dicom_processor"
        description: str = "Processes DICOM medical image files and converts them to PNG images..."
        args_schema: Type[BaseModel] = DicomProcessorInput

    class ChestXRayClassifierTool(BaseTool):
        args_schema: Type[BaseModel] = ChestXRayInput      # image_path: str

融合后取同一形状、改掉两处：

* 契约用**声明式字段表**（不依赖 pydantic/langchain），落盘可读、可枚举校验；
* 入参/返回值都**显式校验**，缺字段、类型不符、越权字段一律拒收并返回可枚举错误码，
  不靠源产品 ``interface.py`` 里那一行表达式求值（动态执行）去猜结构；
  返回文本的解析统一走 :mod:`cxrc.agent.structured`（只经 JSON 解析，不执行文本）。

五类工具覆盖一次胸片随访对比所需的全部动作：
DICOM 取帧 → 几何量测 → 窗宽归一 → 分类锚点 → 随访片段摘取。

**无患者标识**：契约里不含任何患者身份字段，且显式禁止
``PatientID`` 出现在入参/返回值中（见 :data:`FORBIDDEN_ARG_KEYS`）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

# ---- 可枚举错误码 ----------------------------------------------------

E_TOOL_UNKNOWN = "E_TOOL_UNKNOWN"          # 未知工具名（登记时 / 调用时）
E_ARG_MISSING = "E_ARG_MISSING"            # 缺必填字段
E_ARG_TYPE = "E_ARG_TYPE"                  # 字段类型不符
E_ARG_UNEXPECTED = "E_ARG_UNEXPECTED"      # 越权字段：不在契约里
E_ARG_FORBIDDEN = "E_ARG_FORBIDDEN"        # 禁止出现的字段（患者身份等）
E_ARG_ENUM = "E_ARG_ENUM"                  # 取值不在枚举内
E_ARG_RANGE = "E_ARG_RANGE"                # 数值越界
E_RETURN_MISSING = "E_RETURN_MISSING"      # 返回值缺字段
E_RETURN_TYPE = "E_RETURN_TYPE"            # 返回值类型不符
E_RETURN_ENUM = "E_RETURN_ENUM"            # 返回值取值不在枚举内
E_RETURN_SHAPE = "E_RETURN_SHAPE"          # 返回值不是 dict 等约定形状

#: 全部错误码，供前端/台账枚举使用
ERROR_CODES: tuple[str, ...] = (
    E_TOOL_UNKNOWN,
    E_ARG_MISSING,
    E_ARG_TYPE,
    E_ARG_UNEXPECTED,
    E_ARG_FORBIDDEN,
    E_ARG_ENUM,
    E_ARG_RANGE,
    E_RETURN_MISSING,
    E_RETURN_TYPE,
    E_RETURN_ENUM,
    E_RETURN_SHAPE,
)

#: 入参/返回值里一律不得出现的键（患者身份不落工具链）
FORBIDDEN_ARG_KEYS: frozenset[str] = frozenset(
    {"patientid", "patient_id", "patientname", "patient_name", "empi", "idcard"}
)


class ToolContractError(ValueError):
    """契约校验失败。``code`` 是可枚举错误码，``field`` 指出 offending 字段。"""

    def __init__(self, code: str, message: str, *, field: str | None = None, tool: str = "") -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.field = field
        self.tool = tool

    def as_dict(self) -> dict[str, Any]:
        return {
            "error_code": self.code,
            "error": self.message,
            "field": self.field or "",
            "tool": self.tool,
        }


# ---- 声明式字段表 ----------------------------------------------------

#: 支持的字段类型 → Python 类型（bool 不算 int，先判 bool）
TYPE_MAP: dict[str, type | tuple[type, ...]] = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "object": dict,
    "array": (list, tuple),
}

TYPE_ALIASES: dict[str, str] = {
    "str": "string",
    "int": "integer",
    "float": "number",
    "bool": "boolean",
    "dict": "object",
    "list": "array",
}


@dataclass(frozen=True)
class FieldSpec:
    """一个契约字段。``required`` 与 ``default`` 互斥。"""

    name: str
    type: str = "string"
    required: bool = False
    default: Any = None
    enum: tuple[Any, ...] | None = None
    minimum: float | None = None
    maximum: float | None = None
    description: str = ""

    def __post_init__(self) -> None:
        normalized = TYPE_ALIASES.get(self.type, self.type)
        if normalized not in TYPE_MAP:
            raise ValueError(f"字段「{self.name}」类型 {self.type} 不受支持")
        object.__setattr__(self, "type", normalized)

    @property
    def has_default(self) -> bool:
        return not self.required

    def check_type(self, value: Any, *, tool: str = "") -> None:
        expected = TYPE_MAP[self.type]
        if self.type in {"integer", "number", "boolean"}:
            # bool 是 int 的子类，单独挡掉，避免 True 被当成 1
            if isinstance(value, bool) != (self.type == "boolean"):
                raise ToolContractError(
                    E_ARG_TYPE,
                    f"字段「{self.name}」应为 {self.type}，实得 {type(value).__name__}",
                    field=self.name,
                    tool=tool,
                )
        if not isinstance(value, expected):
            raise ToolContractError(
                E_ARG_TYPE,
                f"字段「{self.name}」应为 {self.type}，实得 {type(value).__name__}",
                field=self.name,
                tool=tool,
            )


@dataclass(frozen=True)
class ToolContract:
    """工具契约：名称、用途、类别、入参表、返回值表。"""

    name: str
    category: str
    purpose: str
    input_fields: tuple[FieldSpec, ...] = ()
    return_fields: tuple[FieldSpec, ...] = ()
    description: str = ""

    @property
    def required_args(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.input_fields if f.required)

    def input_schema(self) -> dict[str, Any]:
        return {
            field_spec.name: {
                "type": field_spec.type,
                "required": field_spec.required,
                "default": field_spec.default if not field_spec.required else None,
                "enum": list(field_spec.enum) if field_spec.enum else None,
                "minimum": field_spec.minimum,
                "maximum": field_spec.maximum,
                "description": field_spec.description,
            }
            for field_spec in self.input_fields
        }

    def return_schema(self) -> dict[str, Any]:
        return {
            field_spec.name: {
                "type": field_spec.type,
                "required": field_spec.required,
                "enum": list(field_spec.enum) if field_spec.enum else None,
                "description": field_spec.description,
            }
            for field_spec in self.return_fields
        }

    def describe(self) -> dict[str, Any]:
        """给状态图/前端看的自描述条目。"""
        return {
            "name": self.name,
            "category": self.category,
            "purpose": self.purpose,
            "description": self.description,
            "required_args": list(self.required_args),
            "input_schema": self.input_schema(),
            "return_schema": self.return_schema(),
        }

    def _input_by_name(self) -> dict[str, FieldSpec]:
        return {f.name: f for f in self.input_fields}


# ---- 校验 ------------------------------------------------------------


def scrub_args(args: Mapping[str, Any] | None) -> dict[str, Any]:
    """去掉患者身份键，用于**留痕副本**。

    校验仍看原始入参（要报错就得看得到越权字段），但落进调用链、日志与台账的
    副本必须先把身份键摘掉——错误信息里只点名字段名，不留字段值。
    """
    return {k: v for k, v in dict(args or {}).items() if str(k).lower() not in FORBIDDEN_ARG_KEYS}


def validate_args(contract: ToolContract, args: Mapping[str, Any] | None) -> dict[str, Any]:
    """按契约校验入参并补默认值。

    拒收三种情况：缺必填字段、类型/枚举/范围不符、越权字段（契约外或禁止字段）。
    通过时返回**补齐默认值**后的入参副本，调用方无需再判存在性。
    """
    known = contract._input_by_name()
    provided = dict(args or {})

    for key in provided:
        lowered = str(key).lower()
        if lowered in FORBIDDEN_ARG_KEYS:
            raise ToolContractError(
                E_ARG_FORBIDDEN,
                f"工具「{contract.name}」入参不得携带患者身份字段「{key}」",
                field=str(key),
                tool=contract.name,
            )
        if key not in known:
            raise ToolContractError(
                E_ARG_UNEXPECTED,
                f"工具「{contract.name}」入参含越权字段「{key}」；契约允许字段：{sorted(known)}",
                field=str(key),
                tool=contract.name,
            )

    resolved: dict[str, Any] = {}
    for name, field_spec in known.items():
        if name in provided:
            value = provided[name]
            field_spec.check_type(value, tool=contract.name)
            if field_spec.enum is not None and value not in field_spec.enum:
                raise ToolContractError(
                    E_ARG_ENUM,
                    f"字段「{name}」取值 {value!r} 不在允许集合 {list(field_spec.enum)} 内",
                    field=name,
                    tool=contract.name,
                )
            if field_spec.minimum is not None and isinstance(value, (int, float)):
                if value < field_spec.minimum:
                    raise ToolContractError(
                        E_ARG_RANGE, f"字段「{name}」小于下限 {field_spec.minimum}", field=name, tool=contract.name
                    )
            if field_spec.maximum is not None and isinstance(value, (int, float)):
                if value > field_spec.maximum:
                    raise ToolContractError(
                        E_ARG_RANGE, f"字段「{name}」大于上限 {field_spec.maximum}", field=name, tool=contract.name
                    )
            resolved[name] = value
        elif field_spec.required:
            raise ToolContractError(
                E_ARG_MISSING,
                f"工具「{contract.name}」缺必填字段「{name}」",
                field=name,
                tool=contract.name,
            )
        else:
            resolved[name] = field_spec.default
    return resolved


def validate_return(contract: ToolContract, value: Any) -> dict[str, Any]:
    """按契约校验工具返回值；不符合即视为协议违规（不猜结构、不 eval）。"""
    if not isinstance(value, Mapping):
        raise ToolContractError(
            E_RETURN_SHAPE,
            f"工具「{contract.name}」返回值应为对象，实得 {type(value).__name__}",
            tool=contract.name,
        )
    payload = dict(value)
    for key in payload:
        if str(key).lower() in FORBIDDEN_ARG_KEYS:
            raise ToolContractError(
                E_ARG_FORBIDDEN,
                f"工具「{contract.name}」返回值不得携带患者身份字段「{key}」",
                field=str(key),
                tool=contract.name,
            )
    for field_spec in contract.return_fields:
        if field_spec.name not in payload:
            if field_spec.required:
                raise ToolContractError(
                    E_RETURN_MISSING,
                    f"工具「{contract.name}」返回值缺字段「{field_spec.name}」",
                    field=field_spec.name,
                    tool=contract.name,
                )
            continue
        value_item = payload[field_spec.name]
        expected = TYPE_MAP[field_spec.type]
        ok = isinstance(value_item, expected)
        if ok and field_spec.type in {"integer", "number", "boolean"}:
            ok = isinstance(value_item, bool) == (field_spec.type == "boolean")
        if not ok:
            raise ToolContractError(
                E_RETURN_TYPE,
                f"工具「{contract.name}」返回值字段「{field_spec.name}」应为 {field_spec.type}，"
                f"实得 {type(value_item).__name__}",
                field=field_spec.name,
                tool=contract.name,
            )
        if field_spec.enum is not None and value_item not in field_spec.enum:
            raise ToolContractError(
                E_RETURN_ENUM,
                f"工具「{contract.name}」返回值字段「{field_spec.name}」取值 {value_item!r} "
                f"不在允许集合 {list(field_spec.enum)} 内",
                field=field_spec.name,
                tool=contract.name,
            )
    return payload


# ---- 五类对比工具契约 ------------------------------------------------

CATEGORY_DICOM = "dicom_fetch"        # DICOM 取帧
CATEGORY_GEOMETRY = "geometry_measure"  # 几何量测
CATEGORY_ANCHOR = "quant_anchor"      # 分类锚点
CATEGORY_WINDOW = "window_normalize"  # 窗宽归一
CATEGORY_FOLLOWUP = "followup_snippet"  # 随访片段

#: 五类工具的登记顺序；状态图按启用集合发起待办调用，顺序即声明顺序
TOOL_ORDER: tuple[str, ...] = (
    CATEGORY_DICOM,
    CATEGORY_WINDOW,
    CATEGORY_ANCHOR,
    CATEGORY_GEOMETRY,
    CATEGORY_FOLLOWUP,
)

CONTRACTS: dict[str, ToolContract] = {
    CATEGORY_DICOM: ToolContract(
        name=CATEGORY_DICOM,
        category=CATEGORY_DICOM,
        purpose="按 StudyInstanceUID / SeriesInstanceUID 从 PACS 取本次与既往胸片影像帧",
        description="DICOM 取帧：从 DICOMweb WADO-RS 取指定序列的一帧及其窗宽窗位",
        input_fields=(
            FieldSpec("study_instance_uid", "str", required=True, description="检查级唯一标识"),
            FieldSpec("series_instance_uid", "str", required=True, description="序列级唯一标识"),
            FieldSpec("instance_number", "int", default=1, minimum=1, description="第几帧"),
            FieldSpec("window_center", "number", default=None, minimum=None, maximum=None, description="窗位"),
            FieldSpec("window_width", "number", default=None, minimum=1, description="窗宽"),
        ),
        return_fields=(
            FieldSpec("instance_uid", "str", required=True, description="帧级唯一标识"),
            FieldSpec("frame_number", "int", required=True, description="帧序号"),
            FieldSpec("rows", "int", required=True, description="图像行数"),
            FieldSpec("columns", "int", required=True, description="图像列数"),
            FieldSpec("pixel_spacing", "array", required=False, description="像素间距（mm）"),
        ),
    ),
    CATEGORY_WINDOW: ToolContract(
        name=CATEGORY_WINDOW,
        category=CATEGORY_WINDOW,
        purpose="把两次检查的胸片归一到同一窗宽窗位，避免窗位差被算成病灶变化",
        description="窗宽归一：两侧胸片按同一窗位渲染后才允许做像素级比较",
        input_fields=(
            FieldSpec("frame_ref", "str", required=True, description="待归一的帧标识"),
            FieldSpec("window_center", "number", default=None, description="窗位，缺省用设备推荐值"),
            FieldSpec("window_width", "number", default=None, minimum=1, description="窗宽，缺省用设备推荐值"),
        ),
        return_fields=(
            FieldSpec("normalized_frame_ref", "str", required=True, description="归一后的帧标识"),
            FieldSpec("window_center", "number", required=True, description="实际采用的窗位"),
            FieldSpec("window_width", "number", required=True, description="实际采用的窗宽"),
        ),
    ),
    CATEGORY_ANCHOR: ToolContract(
        name=CATEGORY_ANCHOR,
        category=CATEGORY_ANCHOR,
        purpose="给变化条目挂一个可核对的分类/定量锚点，供医师复核时定位",
        description="分类锚点：给出本次帧的候选表现及其概率区间",
        input_fields=(
            FieldSpec("frame_ref", "str", required=True, description="已取帧的帧标识"),
            FieldSpec("min_confidence", "number", default=0.6, minimum=0.0, maximum=1.0, description="低于该值不采信"),
        ),
        return_fields=(
            FieldSpec("anchor_present", "boolean", required=True, description="是否拿到锚点"),
            FieldSpec("label", "str", required=True, description="锚点标签（无锚点时写无定量锚点）"),
            FieldSpec("confidence", "number", required=True, description="置信度 0–1"),
        ),
    ),
    CATEGORY_GEOMETRY: ToolContract(
        name=CATEGORY_GEOMETRY,
        category=CATEGORY_GEOMETRY,
        purpose="量测两侧同一解剖位置的几何位移，供变化条目引用具体数值",
        description="几何量测：在几何容差内配对同名解剖点并输出位移",
        input_fields=(
            FieldSpec("prior_frame_ref", "str", required=True, description="既往帧标识"),
            FieldSpec("now_frame_ref", "str", required=True, description="本次帧标识"),
            FieldSpec("tolerance_mm", "number", default=2.0, minimum=0.1, maximum=20.0, description="几何容差"),
        ),
        return_fields=(
            FieldSpec("matched_landmarks", "int", required=True, description="配对成功的解剖点数"),
            FieldSpec("distances", "array", required=False, description="逐点位移（mm）"),
        ),
    ),
    CATEGORY_FOLLOWUP: ToolContract(
        name=CATEGORY_FOLLOWUP,
        category=CATEGORY_FOLLOWUP,
        purpose="摘取该检查号下已有的随访/报告片段，作为对比条目的文书旁证",
        description="随访片段：按检查号取既往报告片段（只读，不改写文书）",
        input_fields=(
            FieldSpec("accession_no", "str", required=True, description="检查号"),
            FieldSpec("item_id", "str", default="", description="条目标识，缺省取该检查号最近一条"),
        ),
        return_fields=(
            FieldSpec("has_prior", "boolean", required=True, description="是否存在既往片段"),
            FieldSpec("source", "str", required=True, enum=("报告", "病历", "随访记录"), description="片段来源"),
            FieldSpec("snippet", "str", required=True, description="片段正文"),
        ),
    ),
}


def get_contract(name: str) -> ToolContract:
    """按名取契约；未知工具名抛可枚举的 :class:`ToolContractError`。"""
    try:
        return CONTRACTS[name]
    except KeyError:
        raise ToolContractError(
            E_TOOL_UNKNOWN,
            f"工具「{name}」不在五类对比工具契约内；已登记：{list(CONTRACTS)}",
            tool=name,
        ) from None


def known_tools() -> tuple[str, ...]:
    """已登记的五类工具名（按 :data:`TOOL_ORDER` 顺序）。"""
    return tuple(name for name in TOOL_ORDER if name in CONTRACTS)


def contract_table() -> list[dict[str, Any]]:
    """五类工具的自描述表，供接口/台账直接渲染。"""
    return [CONTRACTS[name].describe() for name in known_tools()]


__all__ = [
    "CATEGORY_ANCHOR",
    "CATEGORY_DICOM",
    "CATEGORY_FOLLOWUP",
    "CATEGORY_GEOMETRY",
    "CATEGORY_WINDOW",
    "CONTRACTS",
    "ERROR_CODES",
    "E_ARG_ENUM",
    "E_ARG_FORBIDDEN",
    "E_ARG_MISSING",
    "E_ARG_RANGE",
    "E_ARG_TYPE",
    "E_ARG_UNEXPECTED",
    "E_RETURN_MISSING",
    "E_RETURN_ENUM",
    "E_RETURN_SHAPE",
    "E_RETURN_TYPE",
    "E_TOOL_UNKNOWN",
    "FORBIDDEN_ARG_KEYS",
    "FieldSpec",
    "TOOL_ORDER",
    "ToolContract",
    "ToolContractError",
    "contract_table",
    "get_contract",
    "known_tools",
    "scrub_args",
    "validate_args",
    "validate_return",
]