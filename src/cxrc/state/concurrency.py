"""并发重放的三道防线：进程内互斥、忙等重试、数据库唯一约束。

一条差异结论从推理到写回 PACS，要经过**读像素 → 算差值 → 医师确认 → 出站
STOW-RS → 落台账**。前三步无副作用，可以随便重跑；后两步不行：同一个幂等键
出站两次，PACS 里就是两份同实例的 SR，放射工作站上医师无从判断哪份为准。

只靠「先查台账、再出站」是不够的——那是 check-then-act，两个线程可能同时查
到「没写过」，然后各发一次。本模块给出三道防线，缺一不可：

1. **进程内互斥**（:func:`key_lock`）：同一个幂等键的写回在进程内串行执行。
   后到的线程拿到锁时，台账里已经有那一行了，直接回放——**一个字节都不发**。
   这是最快、也最省事的一道：同机多线程（Web 面板同时点两次确认、CLI 与服务
   并行跑批）由它挡住。
2. **数据库唯一约束**（`writeback_ledger.idempotency_key` 的 UNIQUE）：跨进程
   的最后一道。进程内互斥管不到另一个进程，DB 层仍只允许一行——落败方拿到
   ``False``，以先落的那份为准，已落定的原记录绝不覆盖。
3. **忙等重试**（:func:`run_with_busy_retry`）：SQLite 是单写者模型。8 个线程
   同时写同一个小库，撞上 ``database is locked`` 是**正常现象**而不是异常，
   正确处置是短暂退避后重试；把 ``busy_timeout`` 调大只是把等待藏进驱动内部，
   遇到长事务仍会失败，因此这里显式重试并逐次退避。

为什么不用 ``busy_timeout`` 一把梭：默认 5 秒在多线程写回下仍可能超时，而把
超时调大到 60 秒会让**真的**死锁等待 60 秒才报错。显式重试把上限控制在秒级，
失败时能说出「第几次重试后仍被占用」，排障有据可依。

跨进程那条路（另一台机器 / 另一个服务实例）由第 2 道防线兜底，本模块不假装
能锁住别的进程——真要跨进程串行，得靠数据库行锁或分布式锁，那不在本产品边界内。
"""

from __future__ import annotations

import functools
import sqlite3
import threading
import time
from contextlib import contextmanager
from typing import Callable, Iterator, TypeVar

#: SQLite 连接等待锁的默认秒数。取 5 秒：与驱动默认一致，短于它的是明确失败，
#: 长于它的是把等待藏进驱动。这里只作为**第一层**缓冲，真正的耐心在重试里。
BUSY_TIMEOUT_SECONDS = 5.0

#: 忙等重试的最大尝试次数（含首次）。6 次 × 指数退避 ≈ 累计 1.5 秒内的抖动，
#: 足以覆盖 8 线程争抢一个小事务的窗口；再多就说明真有长事务或真死锁。
BUSY_MAX_ATTEMPTS = 6

#: 退避基数与上限（秒）。上限防止并发线程「整齐地」在同一个时刻再撞一次。
BUSY_BACKOFF_BASE = 0.02
BUSY_BACKOFF_CAP = 0.4

#: 判定「这是锁冲突、可以重试」的原文标记。SQLite 各版本措辞略有差异
#: （3.x 多为 "database is locked"，WAL 下偶见 "database table is locked"），
#: 因此按小写子串匹配而不是全等。
BUSY_ERROR_MARKERS: tuple[str, ...] = (
    "database is locked",
    "database table is locked",
    "database schema is locked",
)

T = TypeVar("T")


def is_busy_error(exc: BaseException) -> bool:
    """这个异常是不是「库正被别人占着写」，可以退避后重试。

    只认 SQLite 的锁冲突。约束冲突（``IntegrityError``）、语法错、磁盘满一律
    返回 False——那些重试多少次都一样，重试只是把一次明确的失败拖成慢失败。
    """
    if not isinstance(exc, sqlite3.OperationalError):
        return False
    text = str(exc).lower()
    return any(marker in text for marker in BUSY_ERROR_MARKERS)


def run_with_busy_retry(
    func: Callable[[], T],
    *,
    attempts: int = BUSY_MAX_ATTEMPTS,
    backoff_base: float = BUSY_BACKOFF_BASE,
    backoff_cap: float = BUSY_BACKOFF_CAP,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """执行 ``func``；撞上锁冲突就退避重试，重试用尽后**原样抛出**。

    重试次数用尽时抛的是最后一个原始异常（不包一层自定义错误）：上层据此能
    看到 SQLite 的原话（"database is locked"），排障时不用再翻栈。
    """
    if attempts < 1:
        raise ValueError(f"attempts 至少为 1，收到 {attempts}")
    delay = max(backoff_base, 0.0)
    for attempt in range(1, attempts + 1):
        try:
            return func()
        except sqlite3.OperationalError as exc:
            if not is_busy_error(exc) or attempt == attempts:
                raise
            sleep(min(delay, backoff_cap) if backoff_cap > 0 else delay)
            delay *= 2
    raise AssertionError("不可达：循环内要么 return 要么 raise")


def retry_on_busy(
    func: Callable[..., T] | None = None,
    *,
    attempts: int = BUSY_MAX_ATTEMPTS,
    backoff_base: float = BUSY_BACKOFF_BASE,
    backoff_cap: float = BUSY_BACKOFF_CAP,
    sleep: Callable[[float], None] = time.sleep,
):
    """把 :func:`run_with_busy_retry` 包成装饰器（可带参）。

    仓储的写方法统一挂这个装饰器：把「等锁重试」写成**一条声明**而不是每个
    方法各写一遍 try/except，漏网的写路径自然消失。
    """

    def decorate(target: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(target)
        def wrapper(*args: object, **kwargs: object) -> T:
            return run_with_busy_retry(
                lambda: target(*args, **kwargs),
                attempts=attempts,
                backoff_base=backoff_base,
                backoff_cap=backoff_cap,
                sleep=sleep,
            )

        return wrapper

    if func is not None:  # 直接 @retry_on_busy 用法
        return decorate(func)
    return decorate


# ---------------------------------------------------------------------------
# 进程内按幂等键的互斥
# ---------------------------------------------------------------------------

_REGISTRY_LOCK = threading.Lock()
_KEY_LOCKS: dict[str, threading.RLock] = {}
_KEY_LOCK_USERS: dict[str, int] = {}


def key_lock(key: str) -> threading.RLock:
    """取某个幂等键的进程内互斥锁（同一键恒等同一把锁，可重入）。

    用 ``RLock`` 而非 ``Lock``：写回内部还会调台账方法，嵌套取锁时同一线程
    不得自杀。锁表不做淘汰——幂等键的基数等于「检查次数」，进程生命周期内
    可以忽略；真要收敛用 :func:`clear_key_locks`。
    """
    if not str(key).strip():
        raise ValueError("幂等键为空，拒绝加锁：空键会把互斥范围放大到全库")
    with _REGISTRY_LOCK:
        lock = _KEY_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _KEY_LOCKS[key] = lock
        _KEY_LOCK_USERS[key] = _KEY_LOCK_USERS.get(key, 0) + 1
        return lock


@contextmanager
def keyed_guard(key: str) -> Iterator[str]:
    """按幂等键串行化一段临界区。

    用法::

        with keyed_guard(item.idempotency_key):
            if store.find_writeback(item.idempotency_key):
                return  # 回放，不出站
            ...                                        # 出站 + 落台账

    临界区里**不要**放耗时很长的外部调用以外的无关工作——同一键的并发请求会
    在这里排队。真正长耗时的是出站本身，那正是必须串行的部分。
    """
    lock = key_lock(key)
    lock.acquire()
    try:
        yield key
    finally:
        lock.release()
        with _REGISTRY_LOCK:
            remaining = _KEY_LOCK_USERS.get(key, 1) - 1
            if remaining <= 0:
                _KEY_LOCK_USERS.pop(key, None)
            else:
                _KEY_LOCK_USERS[key] = remaining


def active_key_locks() -> int:
    """当前持有（或正在等待）的键锁数量，供测试与排障用。"""
    with _REGISTRY_LOCK:
        return len(_KEY_LOCK_USERS)


def clear_key_locks() -> None:
    """丢弃锁表。仅供测试隔离；产品路径不调用。"""
    with _REGISTRY_LOCK:
        _KEY_LOCKS.clear()
        _KEY_LOCK_USERS.clear()


def connect_sqlite(db_path: str, *, timeout: float = BUSY_TIMEOUT_SECONDS) -> sqlite3.Connection:
    """按本模块的并发约定开一条连接。

    与裸 ``sqlite3.connect`` 的差别只有两处，都是并发必需的：
    ``timeout`` 让驱动自己先等一轮（吸收绝大多数短事务冲突），行工厂统一成
    ``sqlite3.Row``。**不**开 ``check_same_thread=False``：本产品的连接是
    **每线程一条**（见 :meth:`cxrc.state.db.ItemStore._conn`），跨线程共用一条
    连接会让两个线程的游标与事务互相踩，比锁冲突更糟且更难查。
    """
    conn = sqlite3.connect(str(db_path), timeout=timeout)
    conn.row_factory = sqlite3.Row
    return conn


__all__ = [
    "BUSY_BACKOFF_BASE",
    "BUSY_BACKOFF_CAP",
    "BUSY_ERROR_MARKERS",
    "BUSY_MAX_ATTEMPTS",
    "BUSY_TIMEOUT_SECONDS",
    "active_key_locks",
    "clear_key_locks",
    "connect_sqlite",
    "is_busy_error",
    "key_lock",
    "keyed_guard",
    "retry_on_busy",
    "run_with_busy_retry",
]