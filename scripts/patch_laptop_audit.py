"""Patch laptop_audit.py: locate cudart DLL inside site-packages on Windows."""
import io

P = r"D:\Harness\pqqp-overlap\scripts\laptop_audit.py"
s = io.open(P, encoding="utf-8").read()

old = '''        self.lib = None
        for name in ("libcudart.so", "libcudart.so.12", "cudart64_12.dll", "cudart64_110.dll"):
            try:
                self.lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        if self.lib is None:
            raise RuntimeError("libcudart not found")'''

new = '''        self.lib = self._load_cudart()
        if self.lib is None:
            raise RuntimeError("libcudart not found")

    @staticmethod
    def _load_cudart():
        """Try PATH first, then the DLLs shipped inside site-packages/nvidia/*/bin."""
        for name in ("libcudart.so", "libcudart.so.12", "cudart64_12.dll", "cudart64_13.dll",
                     "cudart64_110.dll"):
            try:
                return ctypes.CDLL(name)
            except OSError:
                continue
        import glob
        import site
        roots = list(site.getsitepackages())
        try:
            roots.append(site.getusersitepackages())
        except Exception:  # noqa: BLE001
            pass
        for root in roots:
            for pat in ("nvidia/**/cudart64*.dll", "**/cudart64*.dll"):
                for dll in glob.glob(os.path.join(root, pat), recursive=True):
                    try:
                        if hasattr(os, "add_dll_directory"):
                            os.add_dll_directory(os.path.dirname(dll))
                        return ctypes.CDLL(dll)
                    except OSError:
                        continue
        return None'''

if old in s:
    s = s.replace(old, new)
    io.open(P, "w", encoding="utf-8", newline="\n").write(s)
    print("patched")
else:
    print("MISS pattern")
