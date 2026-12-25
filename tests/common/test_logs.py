"""One line in the log for one message, of the api and of the worker.

The MCP package brings a log handler that is made for a terminal. In a file or in `docker
compose logs` it broke the lines of the api at 80 columns: the id of a document was cut in
two, and grep did not find it. The worker had no handler at all: it wrote warnings without
the time, and never which code it runs."""
from __future__ import annotations

import re
import subprocess
import sys
import uuid

import pytest


@pytest.mark.parametrize("process", ["main", "src.agentrag.worker.settings"])
def test_a_message_is_one_line_with_its_time_and_origin(process):
    message = f"Document {uuid.uuid4()} is deleted but still searchable. When Elasticsearch works again, run a script"
    code = f"import logging, {process}; logging.getLogger('src.agentrag.services').info({message!r})"
    log = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stderr
    line, = [line for line in log.splitlines() if "Document" in line]
    assert re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3} INFO src\.agentrag\.services: " + re.escape(message), line)


def test_a_line_of_the_queue_is_not_written_twice():
    """arq brings its own handler, after ours."""
    code = ("import logging.config, src.agentrag.worker.settings; from arq.logs import default_log_config;"
            "logging.config.dictConfig(default_log_config(False)); logging.getLogger('arq.worker').info('Starting worker')")
    log = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stderr
    assert log.count("Starting worker") == 1
