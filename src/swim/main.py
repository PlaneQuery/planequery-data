import os, time, queue, threading
print(os.environ["ENVIRONMENT"])
import os
from pathlib import Path

from local_archive import enabled_from_env, local_archive_path_from_env

WATCHERS_READY_PATH = Path("/tmp/swim-watchers-ready")
WATCHERS_READY_PATH.unlink(missing_ok=True)

if os.environ["ENVIRONMENT"] == "production":
    SWIM_SFDPS_PATH = "/app/sfdps"
    SWIM_TFMS_PATH = "/app/tfms"
else:
    SWIM_SFDPS_PATH = "/Users/jonahgoode/Documents/PlaneQuery/Code/jumpstart-latest/log"
    SWIM_TFMS_PATH = "/Users/jonahgoode/Documents/PlaneQuery/Code/jumpstart-latest/tfms_log"
MESSAGES_LOG_PATH = os.path.join(SWIM_SFDPS_PATH, "messages.log")

def follow(path: str, poll=0.2):
    while True:
        try:
            f = open(path, "r", encoding="utf-8", errors="replace")
            break
        except FileNotFoundError:
            time.sleep(poll)

    f.seek(0, os.SEEK_END)
    ino = os.fstat(f.fileno()).st_ino

    while True:
        line = f.readline()
        if line:
            yield line
            continue

        time.sleep(poll)
        try:
            if os.stat(path).st_ino != ino:
                f.close()
                f = open(path, "r", encoding="utf-8", errors="replace")
                ino = os.fstat(f.fileno()).st_ino
        except FileNotFoundError:
            pass

def reader_thread(q: queue.Queue):
    """Read and assemble complete XML documents without data loss"""
    buffer = ""
    
    for line in follow(MESSAGES_LOG_PATH):
        buffer += line  # Keep original spacing/newlines
        
        # Look for complete documents
        while True:
            start = buffer.find("<?xml")
            if start == -1:
                break
                
            end = buffer.find("</ns5:MessageCollection>", start)
            if end == -1:
                break
                
            # Extract complete document
            end += len("</ns5:MessageCollection>")
            doc = buffer[start:end]
            q.put(doc)
            buffer = buffer[end:]  # Remove processed document

def worker_thread(q: queue.Queue):
    while True:
        xml_doc = q.get()
        # do your slow processing here
        process(xml_doc)
        q.task_done()

from read_messages import parse_message

def process(xml_doc: str):
    # placeholder
    parse_message(xml_doc)

if os.environ["ENVIRONMENT"] == "production":
    from s3_watcher import start_s3_uploader
    print("Running in production mode")
    local_archive_path = local_archive_path_from_env()
    s3_upload_enabled = enabled_from_env("SWIM_S3_UPLOAD_ENABLED")
    if local_archive_path is None:
        print("Permanent local SWIM archiving is disabled")
    else:
        print(f"Permanent local SWIM archive: {local_archive_path}")
    if s3_upload_enabled:
        print("SWIM S3 uploading is enabled")
    else:
        print("SWIM S3 uploading is disabled")
    # Watch for rolled SFDPS logs and write them to the enabled destinations.
    s3_observer_sfdps = start_s3_uploader(
        log_path=SWIM_SFDPS_PATH,
        bucket="planequery-swim-logs-prod",
        prefix="sfdps-logs",
        local_archive_path=local_archive_path,
        s3_upload_enabled=s3_upload_enabled,
    )
    # Watch for rolled TFMS logs and write them to the enabled destinations.
    s3_observer_tfms = start_s3_uploader(
        log_path=SWIM_TFMS_PATH,
        bucket="planequery-swim-logs-prod",
        prefix="tfms-logs",
        local_archive_path=local_archive_path,
        s3_upload_enabled=s3_upload_enabled,
    )
    WATCHERS_READY_PATH.touch()

q = queue.Queue(maxsize=100_000)  # tune for memory
threading.Thread(target=reader_thread, args=(q,), daemon=True).start()
threading.Thread(target=worker_thread, args=(q,), daemon=True).start()

q.join()  # optional; keeps main alive if you want

try:
    while True:
        print(f"Queue size: {q.qsize()}, Unfinished: {q.unfinished_tasks}")
        time.sleep(1)
except KeyboardInterrupt:
    print("Shutting down...")
    s3_observer_sfdps.stop()
    s3_observer_sfdps.join()
    s3_observer_tfms.stop()
    s3_observer_tfms.join()
