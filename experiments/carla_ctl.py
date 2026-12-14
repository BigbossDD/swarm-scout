"""Check that CARLA is up, and restart it (Windows) when a run hangs or crashes."""
import subprocess
import time
from pathlib import Path


def carla_up(timeout=10):
    try:
        import carla
        c = carla.Client("localhost", 2000)
        c.set_timeout(timeout)
        return c.get_world().get_map().name
    except Exception:
        return None


def restart_carla(exe, wait=70):
    print(f"   [carla] restarting ({exe}) ...", flush=True)
    for name in ("CarlaUE4-Win64-Shipping.exe", "CarlaUE4.exe"):
        subprocess.run(["taskkill", "/F", "/IM", name], capture_output=True)
    time.sleep(5)
    subprocess.Popen([exe, "-RenderOffScreen", "-quality-level=Low"], cwd=str(Path(exe).parent))
    t0 = time.time()
    while time.time() - t0 < wait + 60:
        time.sleep(10)
        name = carla_up()
        if name:
            print(f"   [carla] up: {name} ({time.time() - t0:.0f}s)", flush=True)
            time.sleep(5)
            return True
    print("   [carla] did not come back", flush=True)
    return False
