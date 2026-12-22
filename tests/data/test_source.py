"""Byte sources: local files and HTTP with resumption. No test touches the real network."""

import socket
import urllib.request

import pytest

from chess_engine.data.source import (
    FileStream,
    HttpStream,
    SourceChangedError,
    SourceError,
    open_source,
)

PAYLOAD = bytes(range(256)) * 4  # 1024 bytes


class FakeResponse:
    """Just enough of an HTTP response for HttpStream; ``fail`` is raised by ``read``."""

    def __init__(self, body=b"", fail=None, status=200, headers=None):
        self.body, self.fail, self.status = body, fail, status
        self.headers = {"Content-Length": str(len(PAYLOAD)), **(headers or {})}
        self.closed = False

    def read(self, size):
        if self.fail is not None:
            raise self.fail
        chunk, self.body = self.body[:size], self.body[size:]
        return chunk

    def close(self):
        self.closed = True


def fake_urlopen(monkeypatch, responses):
    timeouts = []

    def urlopen(request, timeout=None):
        timeouts.append(timeout)
        return responses.pop(0)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return timeouts


def read_all(stream, size=64):
    chunks = []
    while chunk := stream.read(size):
        chunks.append(chunk)
    return b"".join(chunks)


def http(url, **kwargs):
    kwargs.setdefault("sleep", lambda seconds: None)
    return HttpStream(url, **kwargs)


# --- Local files -----------------------------------------------------------------------------


def test_file_stream_reads_a_file_and_counts_bytes(tmp_path):
    path = tmp_path / "x.zst"
    path.write_bytes(PAYLOAD)

    with FileStream(path) as stream:
        assert stream.info.size == len(PAYLOAD)
        assert stream.info.etag is None
        assert stream.info.location == str(path)
        assert stream.bytes_read == 0
        assert stream.read(100) == PAYLOAD[:100]
        assert stream.bytes_read == 100
        assert read_all(stream) == PAYLOAD[100:]
        assert stream.bytes_read == len(PAYLOAD)


def test_file_stream_reports_a_missing_file_clearly(tmp_path):
    with pytest.raises(SourceError, match="nothing.zst"):
        FileStream(tmp_path / "nothing.zst")


def test_open_source_picks_files_for_paths(tmp_path):
    path = tmp_path / "x.zst"
    path.write_bytes(PAYLOAD)

    with open_source(str(path)) as stream:
        assert isinstance(stream, FileStream)


def test_open_source_picks_http_for_urls(serve):
    url, _ = serve(PAYLOAD)

    with open_source(url, sleep=lambda s: None) as stream:
        assert isinstance(stream, HttpStream)


def test_closing_a_file_stream_releases_the_file(tmp_path):
    path = tmp_path / "x.zst"
    path.write_bytes(PAYLOAD)

    with FileStream(path) as stream:
        stream.read(1)
    path.unlink()

    assert not path.exists()


# --- HTTP, no faults -------------------------------------------------------------------------


def test_http_stream_reads_the_whole_body(serve):
    url, plan = serve(PAYLOAD)

    with http(url) as stream:
        assert read_all(stream) == PAYLOAD
        assert stream.bytes_read == len(PAYLOAD)

    assert len(plan.requests) == 1
    assert "Range" not in plan.requests[0]["headers"]


def test_http_stream_exposes_the_origin_metadata(serve):
    url, _ = serve(PAYLOAD, etag='"abc"', last_modified="Wed, 01 Oct 2026 00:00:00 GMT")

    with http(url) as stream:
        assert stream.info.location == url
        assert stream.info.etag == '"abc"'
        assert stream.info.last_modified == "Wed, 01 Oct 2026 00:00:00 GMT"
        assert stream.info.size == len(PAYLOAD)


def test_the_user_agent_is_generic(serve):
    url, plan = serve(PAYLOAD)

    with http(url) as stream:
        read_all(stream)

    agent = plan.requests[0]["headers"]["User-Agent"]
    assert agent.startswith("chess-lab")
    assert "@" not in agent
    assert "mutiel" not in agent.lower()


def test_reaching_the_real_end_does_not_reconnect(serve):
    url, plan = serve(PAYLOAD)

    with http(url) as stream:
        read_all(stream)
        assert stream.read(10) == b""
        assert stream.read(10) == b""

    assert len(plan.requests) == 1


def test_a_server_without_content_length_ends_at_the_first_empty_read(serve):
    url, plan = serve(PAYLOAD, send_length=False)

    with http(url) as stream:
        assert stream.info.size is None
        assert read_all(stream) == PAYLOAD

    assert len(plan.requests) == 1


def test_a_server_without_etag_is_fine(serve):
    url, _ = serve(PAYLOAD, etag=None, cuts=[100])

    with http(url) as stream:
        assert stream.info.etag is None
        assert read_all(stream) == PAYLOAD


# --- HTTP, cut connections -------------------------------------------------------------------


def test_a_cut_connection_resumes_with_a_range_from_the_last_byte(serve):
    url, plan = serve(PAYLOAD, cuts=[300, None])

    with http(url) as stream:
        assert read_all(stream) == PAYLOAD

    assert len(plan.requests) == 2
    assert plan.requests[1]["headers"]["Range"] == "bytes=300-"


def test_a_cut_is_not_mistaken_for_the_end_of_the_file(serve):
    url, _ = serve(PAYLOAD, cuts=[10, 20, None])

    with http(url) as stream:
        data = read_all(stream, size=1000)

    assert data == PAYLOAD


def test_many_cuts_are_fine_as_long_as_each_connection_makes_progress(serve):
    url, plan = serve(PAYLOAD, cuts=[50] * 30)

    with http(url, max_retries=2) as stream:
        assert read_all(stream) == PAYLOAD

    assert len(plan.requests) > 10


def test_the_server_cuts_right_after_the_headers(serve):
    url, plan = serve(PAYLOAD, cuts=[0, 0, None])

    with http(url, max_retries=3) as stream:
        assert read_all(stream) == PAYLOAD

    assert len(plan.requests) == 3


def test_retries_are_limited_and_the_error_says_where_it_stopped(serve):
    url, plan = serve(PAYLOAD, cuts=[200] + [0] * 20)

    with pytest.raises(SourceError) as error, http(url, max_retries=3) as stream:
        read_all(stream)

    message = str(error.value)
    assert "3 retries" in message
    assert "200" in message
    assert str(len(PAYLOAD)) in message
    assert message.endswith(": the connection closed before the whole file arrived")
    assert url in message
    assert len(plan.requests) == 1 + 3


def test_the_wait_between_retries_grows_and_is_capped(serve):
    url, _ = serve(PAYLOAD, cuts=[0] * 20)
    waits = []

    with (
        pytest.raises(SourceError),
        HttpStream(url, max_retries=8, backoff=1.0, max_wait=10.0, sleep=waits.append) as stream,
    ):
        read_all(stream)

    assert waits == [1.0, 2.0, 4.0, 8.0, 10.0, 10.0, 10.0, 10.0]


def test_progress_resets_the_retry_budget(serve):
    url, _ = serve(PAYLOAD, cuts=[10, 0, 10, 0, None])
    waits = []

    with HttpStream(url, max_retries=2, backoff=1.0, sleep=waits.append) as stream:
        assert read_all(stream) == PAYLOAD

    assert waits == [1.0, 2.0, 1.0, 2.0]


def test_connection_refused_is_reported_after_the_retries():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    waits = []

    with pytest.raises(SourceError, match="2 retries") as error:
        HttpStream(f"http://127.0.0.1:{port}/x.zst", max_retries=2, sleep=waits.append)

    assert len(waits) == 2
    assert "of unknown:" in str(error.value)  # no response ever told the size
    assert "None" not in str(error.value)  # the reason of the failure is in the message


def test_a_5xx_is_retried(serve):
    url, plan = serve(PAYLOAD, statuses={0: 503, 1: 500})

    with http(url, max_retries=3) as stream:
        assert read_all(stream) == PAYLOAD

    assert len(plan.requests) == 3


def test_a_429_is_retried(serve):
    url, plan = serve(PAYLOAD, statuses={0: 429})

    with http(url, max_retries=3) as stream:
        assert read_all(stream) == PAYLOAD

    assert len(plan.requests) == 2


@pytest.mark.parametrize("status", [400, 403, 404])
def test_other_4xx_are_not_retried(serve, status):
    url, plan = serve(PAYLOAD, statuses={0: status})

    with pytest.raises(SourceError, match=str(status)):
        http(url, max_retries=5)

    assert len(plan.requests) == 1


def test_a_5xx_that_never_ends_exhausts_the_retries(serve):
    url, plan = serve(PAYLOAD, statuses=dict.fromkeys(range(10), 503))

    with pytest.raises(SourceError, match="2 retries.*HTTP 503"):
        http(url, max_retries=2)

    assert len(plan.requests) == 3


# --- HTTP, the file changes or the server cannot resume --------------------------------------


def test_a_changed_etag_on_resume_is_an_error(serve):
    url, _ = serve(PAYLOAD, cuts=[100, None], etags={1: '"v2"'})

    with pytest.raises(SourceChangedError, match="ETag") as error, http(url) as stream:
        read_all(stream)

    assert '"v1"' in str(error.value)
    assert '"v2"' in str(error.value)
    assert isinstance(error.value, SourceError)


def test_a_changed_last_modified_is_an_error_when_there_is_no_etag(serve):
    url, _ = serve(
        PAYLOAD,
        etag=None,
        last_modified="Wed, 01 Oct 2026 00:00:00 GMT",
        last_modifieds={1: "Thu, 02 Oct 2026 00:00:00 GMT"},
        cuts=[100, None],
    )

    with pytest.raises(SourceChangedError, match="Last-Modified"), http(url) as stream:
        read_all(stream)


def test_a_server_that_ignores_range_is_an_error(serve):
    url, _ = serve(PAYLOAD, cuts=[100, None], honor_range=False)

    with pytest.raises(SourceError, match="Range"), http(url) as stream:
        read_all(stream)


def test_an_etag_that_disappears_on_resume_is_an_error(serve):
    url, plan = serve(PAYLOAD, cuts=[100, None])
    plan.etags[1] = ""  # an empty ETag header is a different validator

    with pytest.raises(SourceChangedError), http(url) as stream:
        read_all(stream)


def test_a_resume_is_fine_when_the_last_modified_date_did_not_change(serve):
    url, _ = serve(
        PAYLOAD, etag=None, last_modified="Wed, 01 Oct 2026 00:00:00 GMT", cuts=[100, None]
    )

    with http(url) as stream:
        assert read_all(stream) == PAYLOAD


def test_a_resume_that_answers_another_range_is_an_error(serve):
    url, _ = serve(PAYLOAD, cuts=[100, None], content_ranges={1: "bytes 5-1023/1024"})

    with (
        pytest.raises(SourceError, match="Content-Range 'bytes 5-1023/1024'"),
        http(url) as stream,
    ):
        read_all(stream)


def test_a_resume_without_content_range_is_an_error(serve):
    url, _ = serve(PAYLOAD, cuts=[100, None], content_ranges={1: None})

    with pytest.raises(SourceError, match="Content-Range ''"), http(url) as stream:
        read_all(stream)


# --- reading without a size, defaults and the arguments of the connection --------------------


def test_read_without_a_size_returns_the_rest_even_across_cuts(serve):
    url, plan = serve(PAYLOAD, cuts=[100, 50, None])

    with http(url) as stream:
        assert stream.read() == PAYLOAD
        assert stream.read() == b""

    # The bytes that did arrive are kept: each reconnection continues where the last one ended.
    assert [r["headers"].get("Range") for r in plan.requests] == [None, "bytes=100-", "bytes=150-"]


def test_a_negative_size_also_means_everything(serve):
    url, _ = serve(PAYLOAD, cuts=[100, None])

    with http(url) as stream:
        assert stream.read(-1) == PAYLOAD


def test_reading_zero_bytes_gives_nothing_and_does_not_consume(serve):
    url, plan = serve(PAYLOAD)

    with http(url) as stream:
        assert stream.read(0) == b""
        assert stream.bytes_read == 0
        assert read_all(stream) == PAYLOAD

    assert len(plan.requests) == 1


def test_by_default_there_are_five_retries_waiting_one_second_then_doubling(serve):
    url, plan = serve(PAYLOAD, cuts=[0] * 20)
    waits = []

    with (
        pytest.raises(SourceError, match="5 retries"),
        HttpStream(url, sleep=waits.append) as stream,
    ):
        read_all(stream)

    assert waits == [1.0, 2.0, 4.0, 8.0, 16.0]
    assert len(plan.requests) == 6


def test_by_default_the_wait_is_capped_at_thirty_seconds(serve):
    url, _ = serve(PAYLOAD, cuts=[0] * 20)
    waits = []

    with (
        pytest.raises(SourceError, match="7 retries"),
        HttpStream(url, max_retries=7, sleep=waits.append) as stream,
    ):
        read_all(stream)

    assert waits == [1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0]


def test_the_timeout_is_passed_to_every_connection(monkeypatch):
    timeouts = fake_urlopen(monkeypatch, [FakeResponse(PAYLOAD), FakeResponse(PAYLOAD)])

    with HttpStream("http://x/y.zst") as stream:
        stream.read(10)
    with HttpStream("http://x/y.zst", timeout=7.5) as stream:
        stream.read(10)

    assert timeouts == [30.0, 7.5]


def test_an_error_while_reading_the_body_is_retried_and_named(monkeypatch):
    first = FakeResponse(fail=ConnectionResetError("boom"))
    second = FakeResponse(PAYLOAD)
    fake_urlopen(monkeypatch, [first, second])

    with http("http://x/y.zst") as stream:
        assert read_all(stream) == PAYLOAD

    assert first.closed


def test_an_error_while_reading_the_body_that_keeps_happening_is_reported(monkeypatch):
    responses = [FakeResponse(fail=ConnectionResetError("boom")) for _ in range(4)]
    fake_urlopen(monkeypatch, responses)

    with (
        pytest.raises(SourceError, match="3 retries.*boom"),
        http("http://x/y.zst", max_retries=3) as stream,
    ):
        read_all(stream)

    assert all(response.closed for response in responses)


def test_https_urls_are_read_over_http_not_as_files():
    with pytest.raises(SourceError, match="0 retries"):
        open_source("https://127.0.0.1:9/x.zst", max_retries=0, timeout=2.0)
