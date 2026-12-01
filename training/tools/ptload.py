"""Read a torch .pt checkpoint into numpy without torch (zip + pickle)."""
import pickle, zipfile, numpy as np

_DT = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16, "LongStorage": np.int64,
       "IntStorage": np.int32, "ShortStorage": np.int16, "CharStorage": np.int8, "ByteStorage": np.uint8,
       "BoolStorage": np.bool_, "BFloat16Storage": None}

class _Stub:
    def __init__(self, *a, **k): self.a = a
    def __setstate__(self, s): self.s = s
    def __call__(self, *a, **k): return _Stub(*a)

def load_pt(path):
    zf = zipfile.ZipFile(path)
    names = zf.namelist()
    root = [n for n in names if n.endswith("data.pkl")][0][:-len("data.pkl")]

    def rebuild(storage, offset, size, stride, *rest):
        dt, key = storage
        buf = np.frombuffer(zf.read(root + "data/" + key), dtype=dt)
        if len(size) == 0:
            return buf[offset].copy()
        it = buf.itemsize
        return np.lib.stride_tricks.as_strided(buf[offset:], shape=tuple(size), strides=tuple(s * it for s in stride)).copy()

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if name == "_rebuild_tensor_v2":
                return rebuild
            if name == "_rebuild_parameter":
                return lambda data, *a: data
            if name in _DT:
                return name
            if mod == "collections" and name == "OrderedDict":
                import collections
                return collections.OrderedDict
            try:
                return super().find_class(mod, name)
            except Exception:
                return _Stub

        def persistent_load(self, pid):
            typ, styp, key = pid[0], pid[1], pid[2]
            name = styp if isinstance(styp, str) else getattr(styp, "__name__", str(styp))
            return (_DT.get(name, np.float32), key)

    with zf.open(root + "data.pkl") as f:
        return U(f).load()
