"""Reversible exposure controls for the selected Windows DirectShow camera."""

from contextlib import ExitStack, contextmanager
import ctypes as ct
from dataclasses import dataclass
import sys
from uuid import UUID


_GUID = ct.c_ubyte * 16
_REF = ct.c_void_p
_PTR = ct.POINTER(_REF)
_LONG = ct.c_int32
_ULONG = ct.c_uint32
_PLONG = ct.POINTER(_LONG)
_PULONG = ct.POINTER(_ULONG)

_SYSTEM_DEV_ENUM = "62be5d10-60eb-11d0-bd3b-00a0c911ce86"
_CREATE_DEV_ENUM = "29840822-5b84-11d0-bd3b-00a0c911ce86"
_VIDEO_INPUT = "860bb310-5d01-11d0-bd3b-00a0c911ce86"
_BASE_FILTER = "56a86895-0ad4-11ce-b03a-0020af0ba770"
_CAMERA_CONTROL = "c6e13370-30ac-11d0-a18c-00a0c9118956"
_KS_CONTROL = "28f54685-06fd-11d2-b27a-00a0c9223196"
_TOPOLOGY_INFO = "720d4ac0-7533-11d0-a5d6-28db04c10000"
_CAMERA_TERMINAL = UUID("dff229e6-f70f-11d0-b917-00a0c9223196").bytes_le

_EXPOSURE = 4
_EXPOSURE_PRIORITY = 19
_AUTO = 1
_MANUAL = 2
_KS_GET = 1
_KS_SET = 2
_KS_TOPOLOGY = 0x10000000


def _guid(text):
    return _GUID.from_buffer_copy(UUID(text).bytes_le)


def _method(obj, slot, *argtypes, result=_LONG):
    vtable = ct.cast(obj, ct.POINTER(ct.POINTER(_REF))).contents
    return ct.WINFUNCTYPE(result, _REF, *argtypes)(vtable[slot])


def _release(obj):
    _method(obj, 2, result=_ULONG)(obj)


def _query(obj, iid, scope):
    result = _REF()
    hr = _method(obj, 0, _REF, _PTR)(obj, _guid(iid), ct.byref(result))
    if hr < 0 or not result:
        return None
    scope.callback(_release, result)
    return result


def _camera_filter(index, ole, scope):
    enumerator = _REF()
    hr = ole.CoCreateInstance(_guid(_SYSTEM_DEV_ENUM), None, 1, _guid(_CREATE_DEV_ENUM),
                              ct.byref(enumerator))
    if hr < 0 or not enumerator:
        return None
    scope.callback(_release, enumerator)
    monikers = _REF()
    hr = _method(enumerator, 3, _REF, _PTR, _ULONG)(
        enumerator, _guid(_VIDEO_INPUT), ct.byref(monikers), 0,
    )
    if hr != 0 or not monikers:
        return None
    scope.callback(_release, monikers)

    next_moniker = _method(monikers, 3, _ULONG, _PTR, _PULONG)
    for candidate in range(index + 1):
        moniker = _REF()
        if next_moniker(monikers, 1, ct.byref(moniker), None) != 0 or not moniker:
            return None
        if candidate != index:
            _release(moniker)
    scope.callback(_release, moniker)
    camera = _REF()
    # IMoniker inherits IPersistStream. BindToObject is vtable entry 8.
    hr = _method(moniker, 8, _REF, _REF, _REF, _PTR)(
        moniker, None, None, _guid(_BASE_FILTER), ct.byref(camera),
    )
    if hr < 0 or not camera:
        return None
    scope.callback(_release, camera)
    return camera


def _camera_nodes(camera, scope):
    topology = _query(camera, _TOPOLOGY_INFO, scope)
    if topology is None:
        return ()
    count = _ULONG()
    if _method(topology, 8, _PULONG)(topology, ct.byref(count)) < 0:
        return ()
    nodes = []
    for index in range(count.value):
        kind = _GUID()
        hr = _method(topology, 9, _ULONG, _REF)(topology, index, kind)
        if hr >= 0 and bytes(kind) == _CAMERA_TERMINAL:
            nodes.append(index)
    return tuple(nodes)


class _KsProperty(ct.Structure):
    _fields_ = [("set", _GUID), ("id", _ULONG), ("flags", _ULONG)]


class _KsNodeProperty(ct.Structure):
    _fields_ = [("property", _KsProperty), ("node", _ULONG), ("reserved", _ULONG)]


class _KsCameraValue(ct.Structure):
    _fields_ = [("value", _LONG), ("flags", _ULONG), ("caps", _ULONG)]


class _Priority:
    def __init__(self, pointer, node=None):
        self.pointer = pointer
        self.node = node
        self.ks_property = _method(pointer, 3, _REF, _ULONG, _REF, _ULONG, _PULONG)
        # Some proxies publish only the ULONG data, others the camera value tail.
        self.value_type = _ULONG

    def _invoke(self, payload, flags):
        request = _KsProperty(_guid(_CAMERA_CONTROL), _EXPOSURE_PRIORITY, flags)
        if self.node is not None:
            request.flags |= _KS_TOPOLOGY
            request = _KsNodeProperty(request, self.node, 0)
        returned = _ULONG()
        result = self.ks_property(
            self.pointer, ct.byref(request), ct.sizeof(request), ct.byref(payload),
            ct.sizeof(payload), ct.byref(returned),
        )
        return result >= 0 and (flags != _KS_GET or returned.value >= ct.sizeof(_ULONG))

    def get(self):
        for value_type in (_ULONG, _KsCameraValue):
            payload = value_type()
            if self._invoke(payload, _KS_GET) and payload.value in (0, 1):
                self.value_type = value_type
                return int(payload.value)
        return None

    def set(self, value):
        payload = self.value_type(value) if self.value_type is _ULONG else self.value_type(value, _MANUAL, 0)
        return self._invoke(payload, _KS_SET)


class _Exposure:
    def __init__(self, pointer):
        self.pointer = pointer
        self._get = _method(pointer, 5, _LONG, _PLONG, _PLONG)
        self._set = _method(pointer, 4, _LONG, _LONG, _LONG)
        self._range = _method(pointer, 3, _LONG, *(_PLONG,) * 5)

    def get(self):
        value, flags = _LONG(), _LONG()
        if self._get(self.pointer, _EXPOSURE, ct.byref(value), ct.byref(flags)) < 0:
            return None
        return value.value, flags.value

    def set(self, value, flags):
        return self._set(self.pointer, _EXPOSURE, value, flags) >= 0

    def short_value(self):
        values = [_LONG() for _ in range(5)]
        if self._range(self.pointer, _EXPOSURE, *(ct.byref(value) for value in values)) < 0:
            return None
        minimum, maximum, step, _, flags = (value.value for value in values)
        if not flags & _MANUAL or minimum > -5 or step <= 0 or maximum < minimum:
            return None
        # DirectShow exposure is log2 seconds. -5 means 31.25 ms.
        return minimum + ((min(-5, maximum) - minimum) // step) * step


@dataclass
class CameraControls:
    priority: _Priority | None
    exposure: _Exposure | None
    initial_priority: int | None
    initial_exposure: tuple[int, int] | None
    priority_dirty: bool = False
    exposure_dirty: bool = False

    def disable_priority(self):
        if self.priority is None or self.initial_priority != 1:
            return False
        self.priority_dirty = True
        return self.priority.set(0) and self.priority.get() == 0

    def shorten_exposure(self):
        if self.exposure is None or self.initial_exposure is None:
            return False
        old_value, old_flags = self.initial_exposure
        if old_flags not in (_AUTO, _MANUAL):
            return False
        value = self.exposure.short_value()
        if value is None or old_flags == _MANUAL and old_value <= value:
            return False
        self.exposure_dirty = True
        return self.exposure.set(value, _MANUAL) and self.exposure.get() == (value, _MANUAL)

    def restore(self):
        if self.exposure_dirty:
            value, flags = self.initial_exposure
            if self.exposure.set(value, flags) and (current := self.exposure.get()) is not None:
                # Auto exposure chooses its own value once that mode is restored.
                self.exposure_dirty = current[1] != flags or flags == _MANUAL and current[0] != value
            if self.initial_priority is not None:
                self.priority_dirty = self.priority_dirty or self.priority.get() != self.initial_priority
        if self.priority_dirty:
            if self.priority.set(self.initial_priority) and self.priority.get() == self.initial_priority:
                self.priority_dirty = False
        return not (self.exposure_dirty or self.priority_dirty)


@contextmanager
def dshow_controls(index):
    """Keep control and camera graph on the same thread for the whole session."""
    if sys.platform != "win32" or index < 0:
        yield None
        return
    ole = ct.windll.ole32
    ole.CoInitializeEx.argtypes = (_REF, _ULONG)
    ole.CoInitializeEx.restype = _LONG
    ole.CoCreateInstance.argtypes = (_REF, _REF, _ULONG, _REF, _PTR)
    ole.CoCreateInstance.restype = _LONG
    initialized = ole.CoInitializeEx(None, 2)
    if initialized < 0:
        yield None
        return
    with ExitStack() as scope:
        scope.callback(ole.CoUninitialize)
        camera = _camera_filter(index, ole, scope)
        if camera is None:
            yield None
            return
        pointer = _query(camera, _CAMERA_CONTROL, scope)
        exposure = _Exposure(pointer) if pointer is not None else None
        kernel = _query(camera, _KS_CONTROL, scope)
        priority = None
        original_priority = None
        if kernel is not None:
            for node in (None, *_camera_nodes(camera, scope)):
                prop = _Priority(kernel, node)
                state = prop.get()
                if state in (0, 1):
                    priority, original_priority = prop, state
                    break
        controls = CameraControls(
            priority, exposure, original_priority, exposure.get() if exposure is not None else None,
        )
        try:
            yield controls
        finally:
            controls.restore()
