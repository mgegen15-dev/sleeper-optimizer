"""Gmail drops connections now and then (Dec 30 2026, 5 PM email lost twice). The sender retries."""
import smtplib
import pytest
from email.message import EmailMessage
from report import smtp as S

EC = {"smtp_host": "smtp.example.invalid", "smtp_port": 465}


class FakeSMTP:
    calls = []
    fail = 0

    def __init__(self, host, port, context=None, timeout=None):
        FakeSMTP.calls.append(port)
        self.port = port

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def ehlo(self):
        pass

    def starttls(self, context=None):
        pass

    def login(self, u, p):
        pass

    def send_message(self, m):
        if FakeSMTP.fail > 0:
            FakeSMTP.fail -= 1
            raise smtplib.SMTPServerDisconnected("Connection unexpectedly closed")


def _patch(monkeypatch, fail):
    FakeSMTP.calls, FakeSMTP.fail = [], fail
    monkeypatch.setattr(S.smtplib, "SMTP_SSL", FakeSMTP)
    monkeypatch.setattr(S.smtplib, "SMTP", FakeSMTP)


def test_retries_a_dropped_connection_on_the_other_port(monkeypatch):
    _patch(monkeypatch, fail=1)
    port = S._deliver(EC, "u", "p", EmailMessage(), sleep=lambda s: None)
    assert FakeSMTP.calls == [465, 587] and port == 587


def test_gives_up_with_the_phase_in_the_error(monkeypatch):
    _patch(monkeypatch, fail=99)
    with pytest.raises(S.SendFailed) as e:
        S._deliver(EC, "u", "p", EmailMessage(), attempts=3, sleep=lambda s: None)
    assert "SMTPServerDisconnected at send on 465" in str(e.value) and len(FakeSMTP.calls) == 3
