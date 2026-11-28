"""Windows process containment and memory readings for the CEP supervisor.

Children start suspended, are assigned to a non-inheritable kill-on-close job,
and only then resume. A controller exit therefore cannot leave solver children
running. No process outside this controller's job is terminated.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import hashlib
import os
from pathlib import Path
import subprocess


def _kernel():
    """Declare Win32 signatures explicitly so handles remain correct on 64-bit Python."""
    if os.name != "nt":
        raise RuntimeError("The production supervisor requires Windows Job Objects")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    for name, arguments, result in (
        ("CreateJobObjectW", [ctypes.c_void_p, wintypes.LPCWSTR], wintypes.HANDLE),
        ("CreateMutexW", [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR], wintypes.HANDLE),
        ("CloseHandle", [wintypes.HANDLE], wintypes.BOOL),
        ("SetHandleInformation", [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD], wintypes.BOOL),
        ("SetInformationJobObject", [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD], wintypes.BOOL),
        ("AssignProcessToJobObject", [wintypes.HANDLE, wintypes.HANDLE], wintypes.BOOL),
        ("CreateToolhelp32Snapshot", [wintypes.DWORD, wintypes.DWORD], wintypes.HANDLE),
        ("Thread32First", [wintypes.HANDLE, ctypes.c_void_p], wintypes.BOOL),
        ("Thread32Next", [wintypes.HANDLE, ctypes.c_void_p], wintypes.BOOL),
        ("OpenThread", [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], wintypes.HANDLE),
        ("ResumeThread", [wintypes.HANDLE], wintypes.DWORD),
        ("GlobalMemoryStatusEx", [ctypes.c_void_p], wintypes.BOOL),
    ):
        function = getattr(kernel, name)
        function.argtypes, function.restype = arguments, result
    return kernel


def _check(value):
    """Translate a zero Win32 return value into the original Windows error."""
    if not value:
        raise ctypes.WinError(ctypes.get_last_error())
    return value


class _BasicLimits(ctypes.Structure):
    """JOBOBJECT_BASIC_LIMIT_INFORMATION layout; field order follows Win32."""
    _fields_ = [("process_time", ctypes.c_longlong), ("job_time", ctypes.c_longlong),
                ("flags", wintypes.DWORD), ("minimum", ctypes.c_size_t), ("maximum", ctypes.c_size_t),
                ("active", wintypes.DWORD), ("affinity", ctypes.c_size_t),
                ("priority", wintypes.DWORD), ("scheduling", wintypes.DWORD)]


class _IOCounters(ctypes.Structure):
    """IO_COUNTERS embedded in the extended job-limit structure."""
    _fields_ = [(name, ctypes.c_ulonglong) for name in
                ("read_ops", "write_ops", "other_ops", "read_bytes", "write_bytes", "other_bytes")]


class _ExtendedLimits(ctypes.Structure):
    """JOBOBJECT_EXTENDED_LIMIT_INFORMATION used for kill-on-close containment."""
    _fields_ = [("basic", _BasicLimits), ("io", _IOCounters),
                ("process_memory", ctypes.c_size_t), ("job_memory", ctypes.c_size_t),
                ("peak_process", ctypes.c_size_t), ("peak_job", ctypes.c_size_t)]


class _ThreadEntry(ctypes.Structure):
    """THREADENTRY32 used to locate the suspended child's initial thread."""
    _fields_ = [("size", wintypes.DWORD), ("usage", wintypes.DWORD),
                ("thread_id", wintypes.DWORD), ("owner_pid", wintypes.DWORD),
                ("base_priority", wintypes.LONG), ("delta_priority", wintypes.LONG),
                ("flags", wintypes.DWORD)]


class _MemoryStatus(ctypes.Structure):
    """MEMORYSTATUSEX including physical memory available to the entire system."""
    _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
        (name, ctypes.c_ulonglong) for name in
        ("total_physical", "available_physical", "total_page", "available_page",
         "total_virtual", "available_virtual", "available_extended")]


def available_memory_bytes():
    """Measure currently available physical RAM, independent of solver limits."""
    status = _MemoryStatus()
    status.length = ctypes.sizeof(status)
    _check(_kernel().GlobalMemoryStatusEx(ctypes.byref(status)))
    return int(status.available_physical)


def output_root_mutex_name(root):
    """Use the same lock identity for production, pilots and archived revisions.

    Callers supply the reviewed output-root path. Preserve the original casefold
    and hash format so another process using an earlier release still contends
    for the same mutex instead of writing simultaneously to the same results.
    """
    return "Local\\CEP_" + hashlib.sha256(str(Path(root)).casefold().encode()).hexdigest()[:24]


class ExclusiveRun:
    """A named mutex whose lifetime prevents concurrent writers to one output root."""
    def __init__(self, name):
        self.kernel = _kernel()
        ctypes.set_last_error(0)
        self.handle = _check(self.kernel.CreateMutexW(None, False, name))
        if ctypes.get_last_error() == 183:
            self.close()
            raise RuntimeError("Another CEP supervisor owns this output root")

    def close(self):
        """Release this output-root mutex handle; repeated calls are harmless."""
        if self.handle:
            self.kernel.CloseHandle(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class ProcessJob:
    """Own a child process tree whose lifetime is bounded by this Windows job.

    Starting suspended closes the race in which a solver could spawn workers
    before assignment to the job. The job handle is not inherited: otherwise a
    descendant could keep itself alive after the controller exits.
    """
    def __init__(self):
        self.kernel = _kernel()
        self.handle = _check(self.kernel.CreateJobObjectW(None, None))
        try:
            _check(self.kernel.SetHandleInformation(self.handle, 1, 0))
            limits = _ExtendedLimits()
            limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            _check(self.kernel.SetInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)))
        except BaseException:
            self.close()
            raise

    def start(self, command, **kwargs):
        """Launch hidden and suspended, attach containment, then resume execution."""
        process = subprocess.Popen(command, creationflags=0x4 | 0x08000000, close_fds=True, **kwargs)
        try:
            _check(self.kernel.AssignProcessToJobObject(self.handle, wintypes.HANDLE(int(process._handle))))
            self._resume(process.pid)
        except BaseException:
            process.kill()
            process.wait(timeout=30)
            raise
        return process

    def _resume(self, pid):
        """Resume the suspended child's thread without touching unrelated processes."""
        snapshot = self.kernel.CreateToolhelp32Snapshot(4, 0)  # TH32CS_SNAPTHREAD
        if snapshot == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            entry = _ThreadEntry()
            entry.size = ctypes.sizeof(entry)
            found = self.kernel.Thread32First(snapshot, ctypes.byref(entry))
            while found:
                if int(entry.owner_pid) == pid:
                    thread = _check(self.kernel.OpenThread(2, False, entry.thread_id))
                    try:
                        if self.kernel.ResumeThread(thread) == 0xFFFFFFFF:
                            raise ctypes.WinError(ctypes.get_last_error())
                        return
                    finally:
                        self.kernel.CloseHandle(thread)
                found = self.kernel.Thread32Next(snapshot, ctypes.byref(entry))
            raise RuntimeError(f"Suspended child thread not found: {pid}")
        finally:
            self.kernel.CloseHandle(snapshot)

    def close(self):
        """Close the job handle, terminating any still-owned descendants."""
        if self.handle:
            self.kernel.CloseHandle(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
