"""
serial_bridge.py
Optional USB Serial-to-HTTP bridge for esp32code/esp32code.ino.

Use this if you prefer connecting the ESP32 via USB without Web Serial
(e.g. from Firefox, or as a background process).

Usage:
  python serial_bridge.py --port COM3
  python serial_bridge.py              # auto-detects likely ESP32 USB serial port
"""

import argparse
import json
import re
import sys
import urllib.error
import urllib.request

try:
    import serial
    import serial.tools.list_ports
except ImportError:
    print("Missing dependency 'pyserial'. Install it with: pip install pyserial")
    sys.exit(1)

CSV_RE = re.compile(r"^F1,F2:\s*([0-9.\-]+)\s*,\s*([0-9.\-]+)$")
INLET_RE = re.compile(r"Inlet Flow Rate:\s*([0-9.\-]+)")
OUTLET_RE = re.compile(r"Outlet Flow Rate:\s*([0-9.\-]+)")


def auto_detect_port() -> str | None:
    """Return the most likely ESP32 USB-to-UART serial port, if present."""
    ports = list(serial.tools.list_ports.comports())
    for p in ports:
        desc = f"{p.description} {p.manufacturer}".lower()
        if any(k in desc for k in ("cp210", "ch340", "ch9102", "ftdi", "esp32", "usb serial")):
            return p.device
    return ports[0].device if len(ports) == 1 else None


def post_reading(url: str, f1: float, f2: float) -> None:
    """Send a single (F1, F2) L/min reading to the FastAPI ingest endpoint."""
    payload = json.dumps({"F1": f1, "F2": f2}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=2) as resp:
            print(f"Sent F1={f1:.2f}, F2={f2:.2f} -> HTTP {resp.status}")
    except urllib.error.URLError as exc:
        print(f"Failed to send to {url}: {exc}")


def run_bridge(port: str, baud: int, url: str) -> None:
    """Read ESP32 serial lines continuously and forward F1, F2 to the backend."""
    pending_f1: float | None = None
    print(f"Connecting to {port} @ {baud} baud -> forwarding to {url}")
    with serial.Serial(port, baudrate=baud, timeout=2) as ser:
        while True:
            raw = ser.readline().decode("utf-8", errors="ignore").strip()
            if not raw:
                continue

            m_csv = CSV_RE.match(raw)
            if m_csv:
                pending_f1 = None
                post_reading(url, float(m_csv.group(1)), float(m_csv.group(2)))
                continue

            m_in = INLET_RE.search(raw)
            if m_in:
                pending_f1 = float(m_in.group(1))
                continue

            m_out = OUTLET_RE.search(raw)
            if m_out and pending_f1 is not None:
                f1 = pending_f1
                pending_f1 = None
                post_reading(url, f1, float(m_out.group(1)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Forward ESP32 Serial flow readings to app.py")
    parser.add_argument("--port", type=str, help="Serial port (e.g. COM3 or /dev/ttyUSB0)")
    parser.add_argument("--baud", type=int, default=115200, help="Baud rate (default: 115200)")
    parser.add_argument(
        "--url",
        type=str,
        default="http://127.0.0.1:8000/api/esp32/ingest",
        help="Backend ingest URL",
    )
    args = parser.parse_args()

    port = args.port or auto_detect_port()
    if not port:
        ports = [f"{p.device} ({p.description})" for p in serial.tools.list_ports.comports()]
        print("Could not auto-detect ESP32 serial port. Available ports:", ports or "none")
        print("Pass one explicitly with: python serial_bridge.py --port COM3")
        sys.exit(1)

    try:
        run_bridge(port, args.baud, args.url)
    except KeyboardInterrupt:
        print("\nSerial bridge stopped.")


if __name__ == "__main__":
    main()
