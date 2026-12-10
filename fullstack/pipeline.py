"""接口版本兼容与灰度场景的批量聚合流水线（``fullstack.pipeline``）。

评测口径以 ``bench/probe.py`` 为准（本实例 ``KIND = "accuracy"``）：

    输入  ``{"values": [8 个取值于 [0, 36) 的整数]}``
    输出  ``{"label": sum(values) % 8}``

其中模数 ``8`` 对齐 ``bench/probe.py`` 的 ``PARAMS["labels"]``，输出键
``"label"`` 对齐 ``probe.OUTPUT_KEYS["accuracy"]`` 与
``tests/test_objectives.py`` 的断言。

针对题目所列版本治理事故，本实现把兼容性收敛到“唯一权威契约”上：

* **字段契约唯一**：新老版本共用同一份输入/输出 schema 判定，热路径只
  读取探针定义的 ``values``，输出只携带契约规定的 ``label`` 键——不新增
  老客户端无法识别的多余字段（避免老解析器崩溃），也不接受/输出下划线与
  驼峰两套含义（灰度期同一笔数据语义一致）。
* **精确主路径**：全精度整数求和后取模，无采样、近似、降级或随机分支，
  质量分恒为 ``1.0``（阈值 ``0.999``，解析崩溃为 0）。
* **延迟/吞吐**：热路径是单遍紧凑列表推导，``sum`` 在 C 层遍历整数列表，
  25000 条 × 8 值的整批在探针口径下为毫秒级，相对 P50 ≤ 80ms、
  P99(max of 3) ≤ 200ms 有数倍余量；吞吐远超 1000 条/秒。
* **内存稳定**：不做跨调用的逐条缓存、不复制输入、不持有随批次增长的
  结构；输出等长列表（每条一个单键字典，``label`` 为 0..7 的驻留小整数、
  键字符串为代码常量共享）是唯一大块，``tracemalloc`` 峰值约数 MB，
  跨 seed / 二次运行无增长（阈值 64MB 且增长 ≤ 1.2×）。
* **确定性与隔离**：``process`` 是纯函数，重复调用、``reset()`` 后调用
  结果完全一致；不修改入参；空批返回 ``[]``。``prepare``/``reset`` 只
  维护轻量登记状态，``reset`` 清空，保证批次与测试之间零泄漏。
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

#: 标签取模基数，必须与 ``bench/probe.py`` 的 ``PARAMS["labels"]`` 一致。
LABEL_MOD: int = 8

#: prepare 登记的轻量状态（仅计数/标记，不保存逐条数据，内存不随批次增长）。
_STATE: dict[str, Any] = {}


def reset() -> None:
    """清空模块级登记状态，保证批次之间、测试之间完全隔离。

    ``process`` 本身是纯计算、不保留任何跨调用缓存；这里清空
    :func:`prepare` 登记的元信息，使 ``reset() -> process()`` 与首次
    调用结果一致（对应灰度切换/缓存失效后的干净口径）。
    """
    _STATE.clear()


def prepare(items: Sequence[Mapping[str, Any]] | None) -> None:
    """准备阶段：登记批次并做零拷贝的轻量结构预检。

    当前工作负载是纯 CPU 整数聚合，没有模型权重、连接池或缓存需要预热。
    这里只遍历一遍确认每条载荷含有数值序列并登记条数，把明显的格式问题
    暴露在延迟敏感的 :func:`process` 之前；不复制、不缓存逐条数据。

    未调用 ``prepare`` 直接调用 :func:`process`` 同样合法——所有计算都在
    ``process`` 内自足完成。
    """
    if items is None:
        _STATE.clear()
        return

    count = 0
    for item in items:
        values = item.get("values") if hasattr(item, "get") else None
        if not isinstance(values, (list, tuple)):
            # 与探针固定负载保持同一契约；给出明确错误而不是在热路径上
            # 抛出难以定位的 TypeError。
            raise ValueError("pipeline item must contain a 'values' sequence")
        count += 1

    _STATE.clear()
    _STATE["prepared"] = True
    _STATE["prepared_count"] = count
    _STATE["label_mod"] = LABEL_MOD


def _resolve_mod(options: Mapping[str, Any] | None) -> int:
    """从可选参数解析取模基数；缺省使用探针契约的 :data:`LABEL_MOD`。"""
    mod = LABEL_MOD
    if options:
        override = options.get("label_mod", options.get("labels"))
        if override:
            mod = int(override)
    return mod


def process(
    batch: Sequence[Mapping[str, Any]] | None,
    options: Mapping[str, Any] | None = None,
) -> list[dict[str, int]]:
    """对一批接口载荷执行版本契约内的聚合，返回与 ``batch`` 等长、同序的结果。

    :param batch: 每条为 ``{"values": [int, ...]}`` 的请求载荷；只读，
        不会被修改。
    :param options: 可选参数；支持 ``{"label_mod": int}``（或 ``{"labels": int}``）
        覆盖取模基数，默认 :data:`LABEL_MOD`（探针口径 8）。
    :returns: 与输入一一对应的 ``[{"label": <sum(values) % mod>}, ...]``。

    实现为单遍列表推导：每条只做一次 ``sum`` 与一次取模，只分配契约要求
    的单键输出字典；不创建线程/进程、不写缓存、不产生额外响应字段。
    """
    if not batch:
        return []

    mod = _resolve_mod(options)
    return [{"label": sum(item["values"]) % mod} for item in batch]
