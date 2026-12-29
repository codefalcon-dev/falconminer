import ctypes as c
import sys
from pathlib import Path

lib = c.CDLL(str(Path(__file__).with_name("falcon.dll" if sys.platform == "win32" else "libfalcon.so")))
lib.fm_error.restype = c.c_char_p


class Result(c.Structure):
    _fields_ = [
        ("count", c.c_uint),
        ("nonce", c.c_uint * 64),
        ("sample", c.c_ubyte * 32),
        ("proofs", (c.c_ubyte * 32) * 64),
    ]


def check(code):
    if code:
        raise RuntimeError(lib.fm_error(code).decode())


def devices():
    count = c.c_int()
    check(lib.fm_count(c.byref(count)))
    names = []
    for i in range(count.value):
        name = c.create_string_buffer(256)
        check(lib.fm_name(i, name))
        names.append(name.value.decode())
    if not names:
        raise RuntimeError("No NVIDIA CUDA device detected")
    return names


def sm_count(index):
    """Query the visible device, respecting CUDA_VISIBLE_DEVICES remapping."""
    try:
        driver = c.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
        device, count = c.c_int(), c.c_int()
        # CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
        if not (driver.cuInit(0) or driver.cuDeviceGet(c.byref(device), index)
                or driver.cuDeviceGetAttribute(c.byref(count), 16, device)):
            return count.value
    except (OSError, AttributeError):
        pass
    return 0


def device_keys(names):
    """Follow physical cards when CUDA ordinals change, including identical models."""
    try:
        driver = c.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
        get_uuid = getattr(driver, "cuDeviceGetUuid_v2", driver.cuDeviceGetUuid)
        if not driver.cuInit(0):
            keys = []
            for index in range(len(names)):
                device = c.c_int()
                uuid = (c.c_ubyte * 16)()
                if driver.cuDeviceGet(c.byref(device), index) or get_uuid(c.byref(uuid), device):
                    break
                keys.append(bytes(uuid).hex())
            if len(set(keys)) == len(names):
                return keys
    except (OSError, AttributeError):
        pass
    return [f"{index}:{name}" for index, name in enumerate(names)]


def scan(device, bc3, header, target, count):
    if len(header) != 80 or len(target) != 32 or not 1 <= count <= 1 << 26:
        raise ValueError("Invalid CUDA work")
    result = Result()
    check(lib.fm_scan_v2(device, int(bc3), header, target, count, c.byref(result)))
    return result


def selftest(device):
    vectors = [
        (False, bytes(80), "74621b3d6f090244d2037886d02a5e690d43020c9b5cc3eec6bf9a0c5dc0f774"),
        (True, bytes(80), "3dee43e22a9013835273f41de90f2de4cde152bd38c91cdc22d689ca2d58cab3"),
        (True, bytes(range(80)), "03b6487a252956e8fab71ae80d2e26c1d938b95cf3cd35bf5c343c786e8c31ba"),
    ]
    for algo, header, expected in vectors:
        result = scan(device, algo, header, bytes.fromhex(expected), 1)
        actual = bytes(result.sample).hex()
        if (
            actual != expected
            or result.count != 1
            or result.nonce[0] != int.from_bytes(header[76:], "little")
        ):
            raise RuntimeError(f"GPU {device} failed: {actual} != {expected}")
    print(f"GPU {device}: SHA3-256T + BC3Hash OK")


if __name__ == "__main__":
    for i, name in enumerate(devices()):
        print(name)
        selftest(i)
