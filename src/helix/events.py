from helix.artifacts import JsonlWriter
from helix.schemas import Event
from helix.timing import HostClock, elapsed_ns


class EventSink:
    def __init__(self, writer: JsonlWriter, run_id: str, clock: HostClock, origin_ns: int):
        self.writer, self.run_id, self.clock, self.origin_ns = writer, run_id, clock, origin_ns
        self.seq = 0

    def emit(self, kind: str, request_id: str | None = None, **attributes) -> None:
        record = Event(
            run_id=self.run_id,
            seq=self.seq,
            kind=kind,
            timestamp_utc=self.clock.utc(),
            offset_ns=elapsed_ns(self.origin_ns, self.clock.now_ns()),
            request_id=request_id,
            attributes=attributes,
        )
        self.writer.write(record)
        self.seq += 1
