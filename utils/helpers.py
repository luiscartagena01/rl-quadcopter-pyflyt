import ctypes
import os
import sys
import tempfile

try:
    _libc = ctypes.CDLL("ucrtbase")
except OSError:
    _libc = None


class SuppressOutput:
    """
    Silencia stdout y stderr (Python y DLLs C/C++ en Windows)
    Para enturvias la salida.
    """

    def __enter__(self):
        self._tmp = tempfile.TemporaryFile(mode="w+", encoding="utf-8")
        self._old_stdout_fd = os.dup(1)
        self._old_stderr_fd = os.dup(2)
        self._old_py_stdout = sys.stdout
        self._old_py_stderr = sys.stderr

        sys.stdout.flush()
        sys.stderr.flush()
        if _libc is not None:
            _libc.fflush(None)

        os.dup2(self._tmp.fileno(), 1)
        os.dup2(self._tmp.fileno(), 2)
        if _libc is not None:
            _libc._dup2(self._tmp.fileno(), 1)
            _libc._dup2(self._tmp.fileno(), 2)

        sys.stdout = self._tmp
        sys.stderr = self._tmp

    def __exit__(self, *args):
        sys.stdout.flush()
        sys.stderr.flush()
        if _libc is not None:
            _libc.fflush(None)

        os.dup2(self._old_stdout_fd, 1)
        os.dup2(self._old_stderr_fd, 2)
        if _libc is not None:
            _libc._dup2(self._old_stdout_fd, 1)
            _libc._dup2(self._old_stderr_fd, 2)

        sys.stdout = self._old_py_stdout
        sys.stderr = self._old_py_stderr
        os.close(self._old_stdout_fd)
        os.close(self._old_stderr_fd)
        self._tmp.close()