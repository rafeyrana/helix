from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Protocol

from helix.config import BenchmarkConfig
from helix.events import EventSink
from helix.schemas import DeviceInfo, Phase, WorkloadInfo
from helix.timing import HostClock, elapsed_ns


@dataclass(frozen=True)
class WorkloadCase:
    index: int
    payload: dict


class Workload(Protocol):
    info: WorkloadInfo
    device: DeviceInfo

    def cases(self, config: BenchmarkConfig) -> Iterator[WorkloadCase]: ...
    def execute(self, case: WorkloadCase, context: "CaseContext") -> dict: ...


class CaseContext:
    def __init__(self, request_id: str, sink: EventSink, clock: HostClock):
        self.request_id, self.sink, self.clock = request_id, sink, clock
        self.phases: list[Phase] = []
        self.outputs: dict = {}
        self.next_phase_id = 0

    @contextmanager
    def phase(
        self,
        name: str,
        *,
        synchronize: Callable[[], None] | None = None,
        clock_kind: str = "host_perf_counter",
    ):
        phase_id = str(self.next_phase_id)
        self.next_phase_id += 1
        if synchronize:
            synchronize()
        self.sink.emit("phase.started", self.request_id, phase_id=phase_id, phase=name)
        start = self.clock.now_ns()
        status = "succeeded"
        original = None
        try:
            yield
        except KeyboardInterrupt as error:
            original = error
            status = "cancelled"
            raise
        except Exception as error:
            original = error
            status = "failed"
            raise
        finally:
            synchronization_error = None
            try:
                try:
                    if synchronize:
                        synchronize()
                except (Exception, KeyboardInterrupt) as error:
                    synchronization_error = error
                    if original is None:
                        status = "cancelled" if isinstance(error, KeyboardInterrupt) else "failed"
                duration = elapsed_ns(start, self.clock.now_ns())
                phase = Phase(
                    phase_id=phase_id,
                    name=name,
                    status=status,
                    duration_ns=duration,
                    clock=clock_kind,
                )
                self.phases.append(phase)
                self.sink.emit(
                    "phase.finished",
                    self.request_id,
                    **{
                        "phase_id": phase_id,
                        "phase": name,
                        "status": status,
                        "duration_ns": duration,
                        "clock": clock_kind,
                    },
                )
                if synchronization_error is not None and original is None:
                    raise synchronization_error
            finally:
                # Exceptions retain traceback frames and their model/cache locals.
                original = synchronization_error = None
