"""Connection to the RQ queue served by the rq_worker container."""
from __future__ import annotations

import os

QUEUE_NAME = "annotation_queue"   # the name the rq_worker listens to (docker-compose.yml)


def get_queue(name: str = QUEUE_NAME):
    """-> (redis connection, Queue) or (None, None) when Redis is unreachable."""
    from redis import Redis
    from rq import Queue

    host = os.getenv("REDIS_HOST", "redis")
    port = int(os.getenv("REDIS_PORT", 6379))
    try:
        conn = Redis(host=host, port=port, socket_connect_timeout=1)
        conn.ping()
        return conn, Queue(name, connection=conn)
    except Exception:
        return None, None
