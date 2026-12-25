"""Invariants for the terminal-backend doctor lines (tools-runtime-30): each failure names the backend in
plain words and points at `hermes setup terminal`, never at raw TERMINAL_* env vars."""

import pytest

from hermes_cli import doctor_tools

@pytest.fixture
def issues():
    return []

def _joined(capsys) -> str:
    return capsys.readouterr().out

def test_docker_backend_ready_when_only_podman_resolves(monkeypatch, capsys, issues):
    """A podman-only machine runs the 'docker' backend, so doctor reports Podman as ready."""
    monkeypatch.setattr(doctor_tools, "find_docker", lambda: "/usr/bin/podman")
    probed: list[list[str]] = []
    monkeypatch.setattr(doctor_tools, "_run_ok", lambda cmd, timeout, **kw: probed.append(cmd) or True)
    doctor_tools._check_docker_backend("docker", False, issues)
    out = _joined(capsys)
    assert "Podman (reachable)" in out
    assert not issues
    assert probed == [["/usr/bin/podman", "version"]]


def test_ssh_backend_without_user_is_a_failure(monkeypatch, capsys, issues):
    """The runtime refuses ssh without a user, so doctor must not pass it on a working ``ssh host``."""
    monkeypatch.setenv("TERMINAL_SSH_HOST", "h.example")
    monkeypatch.delenv("TERMINAL_SSH_USER", raising=False)
    monkeypatch.setattr(doctor_tools, "_run_ok", lambda cmd, timeout, **kw: True)
    doctor_tools._check_ssh_backend(issues)
    assert "SSH user not configured" in _joined(capsys)
    assert issues and "hermes setup terminal" in issues[0]
