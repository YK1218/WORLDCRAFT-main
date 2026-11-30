"""Start WorldCraft Live.

    python run.py                    # http://localhost:8000 (camera works on this machine)
    python run.py --https            # also reachable from your phone on the same Wi-Fi
    python run.py --engine mock      # no GPU: simulated room, for building the UI
    python run.py --model depth-anything/DA3-LARGE-1.1
"""
from __future__ import annotations

import argparse
import datetime as dt
import ipaddress
import os
import socket
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def lan_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))  # no packet is sent; this just picks the outgoing interface
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def self_signed_cert(ip: str) -> tuple[Path, Path]:
    """Create (once) a self-signed certificate so phones allow camera access over Wi-Fi."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    folder = ROOT / "certs"
    folder.mkdir(exist_ok=True)
    cert_path, key_path = folder / "cert.pem", folder / "key.pem"
    stamp = folder / "ip.txt"
    if cert_path.exists() and key_path.exists() and stamp.exists() and stamp.read_text() == ip:
        return cert_path, key_path

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "WorldCraft Live (local)")])
    alt = [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
    try:
        alt.append(x509.IPAddress(ipaddress.ip_address(ip)))
    except ValueError:
        pass
    now = dt.datetime.now(dt.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name).issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(minutes=5))
        .not_valid_after(now + dt.timedelta(days=365))
        .add_extension(x509.SubjectAlternativeName(alt), critical=False)
        .sign(key, hashes.SHA256())
    )
    key_path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
                                           serialization.NoEncryption()))
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    stamp.write_text(ip)
    return cert_path, key_path


def main():
    ap = argparse.ArgumentParser(description="WorldCraft Live: live room scanning with Depth Anything 3")
    ap.add_argument("--host", help="default 0.0.0.0 (reachable from your phone), or WORLDCRAFT_HOST in .env")
    ap.add_argument("--port", type=int, help="default 8000, or WORLDCRAFT_PORT in .env")
    ap.add_argument("--https", action=argparse.BooleanOptionalAction, default=None,
                    help="self-signed HTTPS so phones on your Wi-Fi can use their camera (or WORLDCRAFT_HTTPS=1)")
    ap.add_argument("--engine", choices=["auto", "da3", "mock"], help="auto (default): DA3 if a CUDA GPU is found, else mock")
    ap.add_argument("--model", help="Hugging Face id, e.g. depth-anything/DA3NESTED-GIANT-LARGE-1.1")
    ap.add_argument("--scale-model", help="metric model that converts a relative model to meters, "
                                          "e.g. depth-anything/DA3METRIC-LARGE")
    args = ap.parse_args()

    if args.engine:
        os.environ["WORLDCRAFT_ENGINE"] = args.engine
    if args.model:
        os.environ["WORLDCRAFT_MODEL"] = args.model
    if args.scale_model:
        os.environ["WORLDCRAFT_SCALE_MODEL"] = args.scale_model

    # .env fills in whatever the command line and the real environment didn't set.
    from backend.envfile import load_env_file

    loaded = load_env_file(ROOT / ".env")
    args.host = args.host or os.getenv("WORLDCRAFT_HOST", "0.0.0.0")
    args.port = args.port or int(os.getenv("WORLDCRAFT_PORT", "8000"))
    if args.https is None:
        args.https = os.getenv("WORLDCRAFT_HTTPS", "0").strip().lower() in ("1", "true", "yes", "on")

    import uvicorn

    ip = lan_ip()
    ssl = {}
    scheme = "http"
    if args.https:
        cert, key = self_signed_cert(ip)
        ssl = {"ssl_certfile": str(cert), "ssl_keyfile": str(key)}
        scheme = "https"
    print(f"\n  WorldCraft Live")
    if loaded:
        print(f"  Settings from .env: {', '.join(sorted(loaded))}")
    print(f"  This computer:  {scheme}://localhost:{args.port}")
    if args.host in ("0.0.0.0", "::"):
        print(f"  Phone / LAN:    {scheme}://{ip}:{args.port}"
              + ("" if args.https else "   (phones need --https for the camera)"))
    if args.https:
        print("  Your browser will warn about the self-signed certificate once: choose Advanced → Proceed.")
    print()
    uvicorn.run("backend.server:app", host=args.host, port=args.port, log_level="info", **ssl)


if __name__ == "__main__":
    main()
