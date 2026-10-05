from uuid import uuid4


def run_id() -> str:
    return f"run_{uuid4().hex}"


def request_id() -> str:
    return f"req_{uuid4().hex}"
