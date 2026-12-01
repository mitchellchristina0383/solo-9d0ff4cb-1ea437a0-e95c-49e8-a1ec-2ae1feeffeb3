"""瓦片任务协调器（进程内、线程安全）。

职责：
1. 新任务入库后，先把 *连续的瓦片行* 均分给两台执行器（单行图片才退化为按列切分）。
2. 执行器完成手头瓦片后通过 next_task 领活：优先领自己的待办，自己没有时，
   从另一台在线执行器队列 *尾部* 接手其尚未开工的瓦片（work stealing）。
   正在切割的瓦片不进队列，因此始终留在原执行器手中。
3. 执行器掉线（手动模拟或心跳超时）后，其队列中未交付的瓦片全部重派给在线执行器；
   掉线执行器之后的迟到交付凭"任务代次(generation)"识别并拒收。

工时统计（每次"尝试"Attempt）：
- 执行器每次从 next_task 领出一张瓦片即开启一次尝试，计时起点为领活瞬间
  （不含排队等待），终点为协调器对本次回交的处理时刻（验收 / 拒收 / 切割失败）。
- 尝试耗时包含模拟切片睡眠与 Pillow 实际裁切时间。
- 按任务 × 执行器分别累计：已验收用时、未验收用时（拒收 + 失败）、仍在处理尝试数。
- 瓦片全部交齐或任务被新图换下后，若仍有在途尝试（典型：掉线执行器手中
  尚未切完的那张），任务保持"结算中"，待全部在途尝试结束才置为"已结算"。
- 换图后才结束的尝试仍挂在旧任务名下，计入旧任务该执行器的未验收用时。
"""

from __future__ import annotations

import math
import os
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

from .tiler import TileSpec, build_grid

# 瓦片状态
PENDING = "PENDING"        # 尚未派发给任何执行器
ASSIGNED = "ASSIGNED"      # 已派发，等待交付
DELIVERED = "DELIVERED"    # 已交付 PNG

# 执行器状态
ONLINE = "ONLINE"
OFFLINE = "OFFLINE"

# 尝试（一次领活到一次回交处理）状态
ATTEMPT_RUNNING = "RUNNING"        # 仍在执行器手中处理
ATTEMPT_ACCEPTED = "ACCEPTED"      # 回交通过验收
ATTEMPT_REJECTED = "REJECTED"      # 回交被拒收（迟到 / 已交付）
ATTEMPT_FAILED = "FAILED"          # 切割本身报错

# 任务结算状态
JOB_RUNNING = "RUNNING"            # 仍在切片
JOB_SETTLING = "SETTLING"          # 瓦片交齐或已被换下，等待在途尝试结束
JOB_SETTLED = "SETTLED"            # 在途尝试全部结束，工时已结算


@dataclass(frozen=True)
class AssignedTask:
    """一次领活的全部上下文（路径在领活瞬间锁定，换图不影响本次切割）。"""

    tile_id: str
    attempt_id: str
    generation: int
    spec: "TileSpec"
    image_path: str
    output_dir: str


@dataclass
class Tile:
    spec: TileSpec
    state: str = PENDING
    owner: Optional[str] = None          # 当前归属执行器 id
    generation: int = 0                  # 每次（重新）派发 +1，用于迟到结果识别
    attempts: int = 0                    # 派发次数
    delivered_by: Optional[str] = None
    output_path: Optional[str] = None
    rejected_count: int = 0              # 被拒收的迟到交付次数


@dataclass
class Worker:
    worker_id: str
    name: str
    state: str = ONLINE
    delay_seconds: float = 0.3
    last_heartbeat: float = field(default_factory=time.time)
    # 队列元素：(tile_id, 派发时的 generation)
    queue: Deque[Tuple[str, int]] = field(default_factory=deque)
    in_flight: Optional[str] = None      # 当前正在切割的瓦片 id（不参与偷取/重派）
    current_attempt_id: Optional[str] = None  # 当前尝试 id（可能属于已换下的旧任务）
    delivered: int = 0                   # 当前任务的交付数（换图重置）
    rejected: int = 0                    # 当前任务的拒收数（换图重置）
    stolen: int = 0
    wake_event: threading.Event = field(default_factory=threading.Event)
    stop_event: threading.Event = field(default_factory=threading.Event)


@dataclass
class Attempt:
    """一次切片尝试：从执行器领活（开工）到回交被处理（验收/拒收/失败）。"""

    attempt_id: str
    job_id: str
    tile_id: str
    worker_id: str
    generation: int
    started_at: float
    ended_at: Optional[float] = None
    status: str = ATTEMPT_RUNNING
    duration: float = 0.0
    outcome: str = ""                    # 结束原因（验收/拒收理由/失败信息）


@dataclass
class WorkerJobTime:
    """单台执行器在单个任务上的累计工时。"""

    worker_id: str
    name: str
    accepted_seconds: float = 0.0        # 已验收尝试累计用时
    rejected_seconds: float = 0.0        # 未验收（拒收 + 失败）尝试累计用时
    accepted_attempts: int = 0
    rejected_attempts: int = 0
    running_attempts: int = 0            # 仍在处理的尝试数

    def to_dict(self) -> dict:
        return {
            "worker_id": self.worker_id,
            "name": self.name,
            "accepted_seconds": round(self.accepted_seconds, 3),
            "rejected_seconds": round(self.rejected_seconds, 3),
            "total_seconds": round(
                self.accepted_seconds + self.rejected_seconds, 3
            ),
            "accepted_attempts": self.accepted_attempts,
            "rejected_attempts": self.rejected_attempts,
            "running_attempts": self.running_attempts,
        }


@dataclass
class JobRecord:
    """一个任务的完整档案：瓦片表、尝试明细与逐执行器工时。"""

    job_id: str
    source_filename: str
    image_path: str
    job_dir: str
    image_width: int
    image_height: int
    created_at: float
    tiles: Dict[str, Tile]
    tile_order: List[str]
    replaced: bool = False               # 是否被新图换下
    finished_at: Optional[float] = None  # 瓦片全部交齐的时刻
    settled_at: Optional[float] = None   # 在途尝试全部结束的时刻
    attempts: Dict[str, Attempt] = field(default_factory=dict)
    worker_time: Dict[str, WorkerJobTime] = field(default_factory=dict)

    # ------------------------------------------------------ 派生状态
    @property
    def all_delivered(self) -> bool:
        return all(t.state == DELIVERED for t in self.tiles.values())

    @property
    def running_attempt_count(self) -> int:
        return sum(
            1 for a in self.attempts.values() if a.status == ATTEMPT_RUNNING
        )

    @property
    def settle_state(self) -> str:
        if self.settled_at is not None:
            return JOB_SETTLED
        if self.running_attempt_count:
            return JOB_SETTLING
        # 无在途尝试：交齐或被换下即可立即结算
        if self.all_delivered or self.replaced:
            return JOB_SETTLED
        return JOB_RUNNING


class Coordinator:
    def __init__(self, heartbeat_timeout: float = 3.0):
        self._lock = threading.RLock()
        self._heartbeat_timeout = heartbeat_timeout

        self.workers: Dict[str, Worker] = {}

        # 任务档案：新任务插入队首；仅保留当前与最近的历史任务，
        # 淘汰时只移除已结算且不在队首的档案，避免在途尝试失去归属
        self.jobs: Deque[JobRecord] = deque()
        self.active_job_id: Optional[str] = None
        self.job_active: bool = False

        self.events: Deque[dict] = deque(maxlen=300)

        self._reaper_thread: Optional[threading.Thread] = None
        self._reaper_stop = threading.Event()

    # ------------------------------------------------------- 便捷访问
    @property
    def active_job(self) -> Optional[JobRecord]:
        for j in self.jobs:
            if j.job_id == self.active_job_id:
                return j
        return None

    @property
    def previous_job(self) -> Optional[JobRecord]:
        """上一个任务（当前任务之后的最近一个档案）。"""
        seen_active = False
        for j in self.jobs:
            if seen_active:
                return j
            if j.job_id == self.active_job_id:
                seen_active = True
        return None

    @property
    def tiles(self) -> Dict[str, Tile]:
        j = self.active_job
        return j.tiles if j else {}

    @property
    def tile_order(self) -> List[str]:
        j = self.active_job
        return j.tile_order if j else []

    @property
    def job_id(self) -> Optional[str]:
        return self.active_job_id

    @property
    def source_filename(self) -> Optional[str]:
        j = self.active_job
        return j.source_filename if j else None

    @property
    def image_path(self) -> Optional[str]:
        j = self.active_job
        return j.image_path if j else None

    @property
    def job_dir(self) -> Optional[str]:
        j = self.active_job
        return j.job_dir if j else None

    @property
    def image_width(self) -> int:
        j = self.active_job
        return j.image_width if j else 0

    @property
    def image_height(self) -> int:
        j = self.active_job
        return j.image_height if j else 0

    @property
    def created_at(self) -> Optional[float]:
        j = self.active_job
        return j.created_at if j else None

    @property
    def finished_at(self) -> Optional[float]:
        j = self.active_job
        return j.finished_at if j else None

    # ------------------------------------------------------------------ 工具
    def _log(self, message: str, level: str = "INFO") -> None:
        self.events.appendleft(
            {"time": time.time(), "level": level, "message": message}
        )

    def _wake_all(self) -> None:
        for w in self.workers.values():
            w.wake_event.set()

    def _worker_time(self, job: JobRecord, worker_id: str) -> WorkerJobTime:
        wt = job.worker_time.get(worker_id)
        if wt is None:
            wt = WorkerJobTime(
                worker_id=worker_id, name=self.workers[worker_id].name
            )
            job.worker_time[worker_id] = wt
        return wt

    def start_reaper(self) -> None:
        """启动心跳看门狗线程（幂等）。"""
        if self._reaper_thread and self._reaper_thread.is_alive():
            return
        self._reaper_stop.clear()
        self._reaper_thread = threading.Thread(
            target=self._reap_loop, name="coordinator-reaper", daemon=True
        )
        self._reaper_thread.start()

    def stop(self) -> None:
        self._reaper_stop.set()
        with self._lock:
            for w in self.workers.values():
                w.stop_event.set()
                w.wake_event.set()

    def add_worker(self, worker_id: str, name: str, delay_seconds: float) -> None:
        with self._lock:
            self.workers[worker_id] = Worker(
                worker_id=worker_id, name=name, delay_seconds=delay_seconds
            )

    # ------------------------------------------------------------ 任务装载
    def load_job(
        self,
        image_path: str,
        source_filename: str,
        job_dir: str,
        width: int,
        height: int,
        job_id: Optional[str] = None,
    ) -> str:
        """装入一张新底图：重建瓦片表并按连续瓦片行做初始分工。

        若旧任务尚有在途尝试（如掉线执行器还在切的瓦片），旧任务档案保留，
        标记为"已换下、结算中"；这些尝试结束后回交仍按旧任务代次校验，
        其用时计入旧任务的未验收工时。
        """
        with self._lock:
            specs = build_grid(width, height)
            job_id = job_id or uuid.uuid4().hex[:12]
            now = time.time()

            old = self.active_job
            if old is not None:
                old.replaced = True
                inflight = old.running_attempt_count
                self._log(
                    f"任务 {old.job_id} 被新图换下：排队瓦片作废，"
                    f"仍有 {inflight} 次在途尝试，其工时待回交后计入旧任务",
                    level="WARN",
                )
                self._maybe_settle_locked(old)

            record = JobRecord(
                job_id=job_id,
                source_filename=source_filename,
                image_path=image_path,
                job_dir=job_dir,
                image_width=width,
                image_height=height,
                created_at=now,
                tiles={},
                tile_order=[],
            )
            for spec in specs:
                tile = Tile(spec=spec)
                record.tiles[tile.spec.tile_id] = tile
                record.tile_order.append(tile.spec.tile_id)

            self.jobs.appendleft(record)
            # 仅保留最近的少量档案；有在途尝试的任务不能淘汰
            while len(self.jobs) > 10:
                victim = self.jobs[-1]
                if victim.running_attempt_count or victim.job_id == self.active_job_id:
                    break
                self.jobs.pop()
            self.active_job_id = job_id
            self.job_active = True

            # 执行器面向新任务的统计与队列重置；
            # 正在处理旧任务尝试的执行器保留 current_attempt_id，回交后再领新活
            for w in self.workers.values():
                w.queue.clear()
                w.in_flight = None
                w.delivered = 0
                w.rejected = 0
                w.stolen = 0
                w.state = ONLINE
                w.last_heartbeat = now
                if w.current_attempt_id is None:
                    w.wake_event.set()

            self._log(
                f"新任务 {job_id}：{source_filename} {width}x{height}，"
                f"共 {len(specs)} 张瓦片（{specs[-1].row + 1} 行 x "
                f"{specs[-1].col + 1} 列）"
            )
            self._initial_split()
            self._wake_all()
            return job_id

    def _initial_split(self) -> None:
        """按连续瓦片行把瓦片均分给各执行器。"""
        job = self.active_job
        if not job or not job.tiles or not self.workers:
            return
        worker_ids = list(self.workers.keys())
        n = len(worker_ids)
        total_rows = job.tiles[job.tile_order[-1]].spec.row + 1
        total_cols = job.tiles[job.tile_order[-1]].spec.col + 1

        bands: List[List[str]] = [[] for _ in range(n)]
        if total_rows >= n:
            # 行优先：每台分到连续的若干整行
            band = math.ceil(total_rows / n)
            for tile_id in job.tile_order:
                row = job.tiles[tile_id].spec.row
                idx = min(row // band, n - 1)
                bands[idx].append(tile_id)
        else:
            # 行数少于执行器数（典型为单行图）：按列连续切分
            chunk = math.ceil(len(job.tile_order) / n)
            for idx, wid in enumerate(worker_ids):
                bands[idx] = job.tile_order[idx * chunk : (idx + 1) * chunk]

        for idx, wid in enumerate(worker_ids):
            for tile_id in bands[idx]:
                self._assign(tile_id, wid, reason="初始分工")
            self._log(
                f"{self.workers[wid].name} 初始领取 {len(bands[idx])} 张瓦片"
            )

    def _assign(self, tile_id: str, worker_id: str, reason: str) -> None:
        """把瓦片派发给某执行器（调用方需持锁）。"""
        tile = self.tiles[tile_id]
        tile.state = ASSIGNED
        tile.owner = worker_id
        tile.generation += 1
        tile.attempts += 1
        self.workers[worker_id].queue.append((tile_id, tile.generation))
        self._log(
            f"{reason}：瓦片 {tile_id} -> {self.workers[worker_id].name}"
            f"（代次 {tile.generation}）"
        )

    def _open_attempt(
        self, job: JobRecord, tile_id: str, worker_id: str, generation: int
    ) -> str:
        """领活即开工：登记一次尝试并开始计时（调用方需持锁）。"""
        attempt_id = uuid.uuid4().hex[:16]
        attempt = Attempt(
            attempt_id=attempt_id,
            job_id=job.job_id,
            tile_id=tile_id,
            worker_id=worker_id,
            generation=generation,
            started_at=time.time(),
        )
        job.attempts[attempt_id] = attempt
        wt = self._worker_time(job, worker_id)
        wt.running_attempts += 1
        return attempt_id

    def _close_attempt(
        self,
        job: JobRecord,
        attempt_id: str,
        status: str,
        outcome: str,
    ) -> Optional[Attempt]:
        """结束一次尝试：停表并把用时累计到对应执行器（调用方需持锁）。"""
        attempt = job.attempts.get(attempt_id)
        if attempt is None or attempt.status != ATTEMPT_RUNNING:
            return None
        now = time.time()
        attempt.status = status
        attempt.ended_at = now
        attempt.duration = max(0.0, now - attempt.started_at)
        attempt.outcome = outcome

        wt = self._worker_time(job, attempt.worker_id)
        wt.running_attempts -= 1
        if status == ATTEMPT_ACCEPTED:
            wt.accepted_seconds += attempt.duration
            wt.accepted_attempts += 1
        else:
            wt.rejected_seconds += attempt.duration
            wt.rejected_attempts += 1
        return attempt

    # ----------------------------------------------------- 执行器侧接口
    def heartbeat(self, worker_id: str) -> None:
        with self._lock:
            w = self.workers.get(worker_id)
            if w and w.state == ONLINE:
                w.last_heartbeat = time.time()

    def next_task(self, worker_id: str) -> Optional[AssignedTask]:
        """执行器领取下一张瓦片。

        顺序：自己队列 -> 空闲则从其他在线执行器队列尾部偷取尚未开工的瓦片。
        返回 AssignedTask，没有活时返回 None。
        只有当前活动任务的瓦片会被领出；旧任务的在途尝试结束后才能领新活。
        """
        with self._lock:
            w = self.workers.get(worker_id)
            if not w or w.state != ONLINE or not self.job_active:
                return None
            # 旧任务在途尝试未结束前，不分配新任务的瓦片
            if w.current_attempt_id is not None:
                return None
            w.last_heartbeat = time.time()
            job = self.active_job
            assert job is not None

            # 1. 自己的待办
            while w.queue:
                tile_id, gen = w.queue.popleft()
                tile = job.tiles.get(tile_id)
                if (
                    tile
                    and tile.state == ASSIGNED
                    and tile.owner == worker_id
                    and tile.generation == gen
                ):
                    w.in_flight = tile_id
                    attempt_id = self._open_attempt(job, tile_id, worker_id, gen)
                    w.current_attempt_id = attempt_id
                    return AssignedTask(
                        tile_id,
                        attempt_id,
                        gen,
                        tile.spec,
                        job.image_path,
                        os.path.join(job.job_dir, "tiles"),
                    )
                # 队列里残留的失效条目（理论上会被重派流程清掉，这里兜底丢弃）

            # 2. work stealing：挑队列最长的在线执行器，接手其尾部一半
            victims = [
                other
                for other in self.workers.values()
                if other.worker_id != worker_id
                and other.state == ONLINE
                and other.queue
            ]
            if not victims:
                return None
            victim = max(victims, key=lambda o: len(o.queue))
            steal_count = max(1, math.ceil(len(victim.queue) / 2))

            stolen: List[Tuple[str, int]] = []
            for _ in range(steal_count):
                if not victim.queue:
                    break
                entry = victim.queue.pop()
                tile_id, gen = entry
                tile = job.tiles.get(tile_id)
                if (
                    tile
                    and tile.state == ASSIGNED
                    and tile.owner == victim.worker_id
                    and tile.generation == gen
                ):
                    stolen.append(entry)

            if not stolen:
                return None

            # 偷到的第一张立即开工，其余进自己队列
            first_id, _old_gen = stolen[0]
            for extra_id, _ in stolen[1:]:
                tile = job.tiles[extra_id]
                tile.owner = worker_id
                tile.generation += 1
                tile.attempts += 1
                w.queue.append((extra_id, tile.generation))
                w.stolen += 1
                self._log(
                    f"工作偷取：{w.name} 从 {victim.name} 接手未开工瓦片 "
                    f"{extra_id}（代次 {tile.generation}）"
                )

            tile = job.tiles[first_id]
            tile.owner = worker_id
            tile.generation += 1
            tile.attempts += 1
            w.in_flight = first_id
            w.stolen += 1
            attempt_id = self._open_attempt(
                job, first_id, worker_id, tile.generation
            )
            w.current_attempt_id = attempt_id
            self._log(
                f"工作偷取：{w.name} 空闲，从 {victim.name} 接手未开工瓦片 "
                f"{first_id} 并立即开工（代次 {tile.generation}）"
            )
            return AssignedTask(
                first_id,
                attempt_id,
                tile.generation,
                tile.spec,
                job.image_path,
                os.path.join(job.job_dir, "tiles"),
            )

    def deliver(
        self,
        worker_id: str,
        tile_id: str,
        attempt_id: str,
        generation: int,
        output_path: str,
    ) -> Tuple[bool, str]:
        """执行器交付成品。代次不匹配 / 已重派 / 已交付 / 任务已换下 -> 拒收。

        尝试可能属于已被换下的旧任务：此时旧任务瓦片表仍在，回交一律不验收，
        用时计入旧任务的未验收工时，与当前任务互不影响。
        """
        with self._lock:
            w = self.workers.get(worker_id)
            if not w:
                return False, "未知执行器"

            # 定位尝试所属任务（当前或历史档案）
            job = next(
                (j for j in self.jobs if attempt_id in j.attempts), None
            )
            attempt = job.attempts[attempt_id] if job else None
            if job is None or attempt is None:
                return False, "未知尝试"
            tile = job.tiles.get(tile_id)
            if tile is None:
                closed = self._close_attempt(
                    job, attempt_id, ATTEMPT_REJECTED, "瓦片不存在"
                )
                self._after_attempt_locked(job, worker_id, attempt_id)
                self._maybe_settle_locked(job)
                return False, "未知瓦片"

            is_active = job.job_id == self.active_job_id

            def reject(reason: str, detail: str) -> Tuple[bool, str]:
                tile.rejected_count += 1
                if is_active:
                    w.rejected += 1
                closed = self._close_attempt(
                    job, attempt_id, ATTEMPT_REJECTED, reason
                )
                dur = f"{closed.duration:.2f}s" if closed else "-"
                self._log(
                    f"拒收 {w.name} 的瓦片 {tile_id}（任务 {job.job_id}）："
                    f"{detail}，本次尝试用时 {dur} 计入未验收工时",
                    level="WARN",
                )
                self._after_attempt_locked(job, worker_id, attempt_id)
                self._maybe_settle_locked(job)
                return False, reason

            # 任务已被新图换下：换图后才结束的尝试一律不验收，
            # 但工时仍计入旧任务的未验收用时
            if not is_active:
                return reject(
                    "任务已换下，迟到结果拒收",
                    f"该任务已被新图（{self.active_job_id or '无'}）换下",
                )

            if tile.state == DELIVERED:
                return reject("瓦片已交付，迟到结果拒收", "该瓦片已交付")

            if tile.owner != worker_id or tile.generation != generation:
                owner_name = (
                    self.workers[tile.owner].name
                    if tile.owner in self.workers
                    else "无"
                )
                return reject(
                    "瓦片已重派，迟到结果拒收",
                    f"归属已变为 {owner_name}（交付代次 {generation}，"
                    f"当前代次 {tile.generation}）",
                )

            tile.state = DELIVERED
            tile.delivered_by = worker_id
            tile.output_path = output_path
            w.delivered += 1
            closed = self._close_attempt(
                job, attempt_id, ATTEMPT_ACCEPTED, "验收通过"
            )
            dur = f"{closed.duration:.2f}s" if closed else "-"
            self._log(
                f"验收：{w.name} 交付瓦片 {tile_id} "
                f"({tile.spec.width}x{tile.spec.height} PNG)，"
                f"本次尝试用时 {dur}"
            )
            self._after_attempt_locked(job, worker_id, attempt_id)
            self._maybe_finish_locked(job)
            self._maybe_settle_locked(job)
            return True, "已验收"

    def task_failed(
        self,
        worker_id: str,
        tile_id: str,
        attempt_id: str,
        generation: int,
        error: str,
    ) -> None:
        """切割本身报错时：尝试按未验收计工时；瓦片退回待办并重派，避免卡死。"""
        with self._lock:
            w = self.workers.get(worker_id)
            if not w:
                return
            job = next(
                (j for j in self.jobs if attempt_id in j.attempts), None
            )
            if job is None:
                return
            tile = job.tiles.get(tile_id)
            closed = self._close_attempt(
                job, attempt_id, ATTEMPT_FAILED, f"切割失败：{error}"
            )
            self._log(
                f"{w.name} 切割瓦片 {tile_id} 失败（任务 {job.job_id}，{error}）"
                + (f"，用时 {closed.duration:.2f}s 计入未验收工时" if closed else ""),
                level="WARN",
            )
            self._after_attempt_locked(job, worker_id, attempt_id)

            # 只有当前活动任务的瓦片才参与重派；旧任务已换下，瓦片直接作废
            if (
                tile is not None
                and job.job_id == self.active_job_id
                and tile.state != DELIVERED
                and tile.owner == worker_id
                and tile.generation == generation
            ):
                tile.state = PENDING
                tile.owner = None
                self._redistribute_pending()
            self._maybe_settle_locked(job)

    def _after_attempt_locked(
        self, job: JobRecord, worker_id: str, attempt_id: str
    ) -> None:
        """尝试结束后清理执行器手上的标记（调用方需持锁）。"""
        w = self.workers[worker_id]
        if w.current_attempt_id == attempt_id:
            w.current_attempt_id = None
            # 活动任务的在切标记在此清空；旧任务的标记在换图/掉线时已清空
            w.in_flight = None
        w.wake_event.set()  # 唤醒等待领新活的线程（含换下后可领新图的场景）

    # ------------------------------------------------------------ 掉线/恢复
    def set_offline(self, worker_id: str, cause: str = "手动模拟掉线") -> None:
        with self._lock:
            self._mark_offline(worker_id, cause)

    def set_online(self, worker_id: str) -> None:
        with self._lock:
            w = self.workers.get(worker_id)
            if not w or w.state == ONLINE:
                return
            w.state = ONLINE
            w.last_heartbeat = time.time()
            # 队列此前已在掉线时清空；这里再兜底一次，防止迟到残留
            w.queue.clear()
            # 若手中是旧任务的在途尝试则保留，等其回交后再领新活
            if w.current_attempt_id is None:
                w.in_flight = None
            w.wake_event.set()
            self._log(f"{w.name} 恢复在线，可重新领取瓦片")
            self._redistribute_pending()

    def _mark_offline(self, worker_id: str, cause: str) -> None:
        """调用方需持锁。

        队列中未开工的瓦片与手中在切瓦片的 *归属* 都要重派给在线执行器：
        重派即更换 owner 并提升 generation，掉线执行器此后的任何交付
        （含在切瓦片的迟到结果）都会在 deliver() 被代次校验拒收。
        正在切割的尝试本身不取消——执行器线程仍把它切完，其用时将计入
        该任务的未验收工时，因此任务可能在瓦片交齐后仍处于"结算中"。
        """
        w = self.workers.get(worker_id)
        if not w or w.state == OFFLINE:
            return
        w.state = OFFLINE

        job = self.active_job
        reclaimed: List[str] = []
        while w.queue:
            tile_id, gen = w.queue.popleft()
            tile = job.tiles.get(tile_id) if job else None
            if (
                tile
                and tile.state == ASSIGNED
                and tile.owner == worker_id
                and tile.generation == gen
            ):
                tile.state = PENDING
                tile.owner = None
                reclaimed.append(tile_id)

        inflight_id = w.in_flight
        if inflight_id and job:
            tile = job.tiles.get(inflight_id)
            if tile and tile.state == ASSIGNED and tile.owner == worker_id:
                # 在切瓦片同样立即重派；原执行器切完后的交付将因代次不符被拒收。
                # 尝试记录保留（仍在 RUNNING），回交时停表并计入未验收工时。
                tile.state = PENDING
                tile.owner = None
                reclaimed.append(inflight_id)
                self._log(
                    f"{w.name} 在切瓦片 {inflight_id} 随掉线一并重派，"
                    f"其迟到结果将被拒收且用时计入未验收工时",
                    level="WARN",
                )
        w.in_flight = None

        self._log(
            f"{w.name} 掉线（{cause}）：共回收 {len(reclaimed)} 张未交付瓦片重派",
            level="WARN",
        )
        self._redistribute_pending()

    def _redistribute_pending(self) -> None:
        """把所有 PENDING 瓦片轮询派给在线且队列最短的执行器。"""
        online = [w for w in self.workers.values() if w.state == ONLINE]
        if not online or not self.job_active:
            return
        for tile_id in self.tile_order:
            tile = self.tiles[tile_id]
            if tile.state != PENDING:
                continue
            target = min(online, key=lambda w: len(w.queue))
            self._assign(tile_id, target.worker_id, reason="掉线重派")

    def _reap_loop(self) -> None:
        while not self._reaper_stop.wait(0.5):
            with self._lock:
                if not self.job_active:
                    continue
                now = time.time()
                for wid, w in list(self.workers.items()):
                    if (
                        w.state == ONLINE
                        and now - w.last_heartbeat > self._heartbeat_timeout
                    ):
                        self._mark_offline(
                            wid,
                            f"心跳超时 {self._heartbeat_timeout:.0f}s",
                        )

    # ------------------------------------------------------------- 调速
    def set_speed(self, worker_id: str, delay_seconds: float) -> None:
        with self._lock:
            w = self.workers.get(worker_id)
            if not w:
                return
            w.delay_seconds = max(0.0, min(2.0, float(delay_seconds)))
            w.wake_event.set()  # 唤醒正在睡眠的执行器，尽快套用新速度

    # ------------------------------------------------------------- 结算
    def _maybe_finish_locked(self, job: JobRecord) -> None:
        """瓦片全部交齐：任务停止接活，但在途尝试未结束前仅为"结算中"。"""
        if (
            job.job_id == self.active_job_id
            and self.job_active
            and job.all_delivered
        ):
            self.job_active = False
            job.finished_at = time.time()
            duration = job.finished_at - job.created_at
            inflight = job.running_attempt_count
            if inflight:
                self._log(
                    f"全部 {len(job.tiles)} 张瓦片交付完成（用时 {duration:.2f}s），"
                    f"但仍有 {inflight} 次在途尝试（掉线补片迟到回交），"
                    f"任务进入结算中，工时暂不结算",
                    level="WARN",
                )
            else:
                self._log(
                    f"全部 {len(job.tiles)} 张瓦片交付完成，用时 {duration:.2f}s"
                )

    def _maybe_settle_locked(self, job: JobRecord) -> None:
        """在途尝试全部结束且（瓦片交齐或任务被换下）时，锁定工时结算。"""
        if job.settled_at is not None:
            return
        if job.running_attempt_count:
            return
        if not (job.all_delivered or job.replaced):
            return
        job.settled_at = time.time()
        if job.replaced and not job.all_delivered:
            self._log(
                f"旧任务 {job.job_id} 在途尝试全部结束：未交齐即被换下，"
                f"工时按已发生尝试结算"
            )
        else:
            parts = []
            for wt in job.worker_time.values():
                parts.append(
                    f"{wt.name} 已验收 {wt.accepted_seconds:.2f}s/"
                    f"未验收 {wt.rejected_seconds:.2f}s"
                )
            self._log(
                f"任务 {job.job_id} 已结算：" + "；".join(parts)
            )

    # ------------------------------------------------------------- 快照
    def _job_snapshot(self, job: JobRecord, is_active: bool) -> dict:
        counts = {PENDING: 0, ASSIGNED: 0, DELIVERED: 0}
        for t in job.tiles.values():
            counts[t.state] += 1
        total = len(job.tiles)
        settle_state = job.settle_state
        # 两台执行器都要出现（即使该任务上完全没碰过瓦片，也给零值行）
        worker_time = []
        for wid, w in self.workers.items():
            wt = job.worker_time.get(wid)
            worker_time.append(
                wt.to_dict() if wt is not None
                else WorkerJobTime(wid, w.name).to_dict()
            )
        return {
            "job_id": job.job_id,
            "active": is_active and self.job_active,
            "is_current": is_active,
            "source_filename": job.source_filename,
            "image_width": job.image_width,
            "image_height": job.image_height,
            "total": total,
            "counts": counts,
            "progress": round(counts[DELIVERED] / total, 4) if total else 0,
            "created_at": job.created_at,
            "finished_at": job.finished_at,
            "settled_at": job.settled_at,
            "replaced": job.replaced,
            "settle_state": settle_state,
            "settle_state_text": {
                JOB_RUNNING: "进行中",
                JOB_SETTLING: "结算中（等待在途尝试）",
                JOB_SETTLED: "已结算",
            }[settle_state],
            "running_attempts": job.running_attempt_count,
            "duration": round(
                (job.finished_at or time.time()) - job.created_at, 2
            )
            if job.created_at
            else None,
            "worker_time": worker_time,
        }

    def snapshot(self) -> dict:
        """供前端轮询的完整只读状态。"""
        with self._lock:
            job = self.active_job
            tiles_out = []
            counts = {PENDING: 0, ASSIGNED: 0, DELIVERED: 0}
            if job:
                for tid in job.tile_order:
                    t = job.tiles[tid]
                    counts[t.state] += 1
                    tiles_out.append(
                        {
                            "tile_id": tid,
                            "row": t.spec.row,
                            "col": t.spec.col,
                            "width": t.spec.width,
                            "height": t.spec.height,
                            "state": t.state,
                            "owner": t.owner,
                            "owner_name": self.workers[t.owner].name
                            if t.owner and t.owner in self.workers
                            else None,
                            "delivered_by": t.delivered_by,
                            "attempts": t.attempts,
                            "rejected_count": t.rejected_count,
                            "download": f"/api/tiles/{tid}/download"
                            if t.state == DELIVERED
                            else None,
                        }
                    )

            workers_out = []
            for wid, w in self.workers.items():
                workers_out.append(
                    {
                        "worker_id": wid,
                        "name": w.name,
                        "state": w.state,
                        "delay_seconds": w.delay_seconds,
                        "queue_length": len(w.queue),
                        "in_flight": w.in_flight,
                        "current_attempt_id": w.current_attempt_id,
                        "delivered": w.delivered,
                        "rejected": w.rejected,
                        "stolen": w.stolen,
                        "last_heartbeat_age": max(
                            0.0, time.time() - w.last_heartbeat
                        ),
                    }
                )

            total = len(job.tiles) if job else 0
            job_out = self._job_snapshot(job, True) if job else None
            prev = self.previous_job
            prev_out = self._job_snapshot(prev, False) if prev else None

            return {
                "job": job_out
                or {
                    "job_id": None,
                    "active": False,
                    "total": 0,
                    "counts": counts,
                    "progress": 0,
                    "worker_time": [
                        WorkerJobTime(wid, w.name).to_dict()
                        for wid, w in self.workers.items()
                    ],
                },
                "previous_job": prev_out,
                "workers": workers_out,
                "tiles": tiles_out,
                "events": list(self.events),
                "server_time": time.time(),
            }
