import socket, struct, time, sys

name = sys.argv[1] if len(sys.argv) > 1 else "session_001.bin"
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("127.0.0.1", 20777))
sock.settimeout(1.0)
count = 0
try:
    with open(name, "wb") as f:
        while True:
            try:
                data, _ = sock.recvfrom(4096)
            except socket.timeout:
                continue
            f.write(struct.pack("<dH", time.time(), len(data)) + data)
            count += 1
            if count % 200 == 0:
                f.flush()
except KeyboardInterrupt:
    print(f"Stopped. {count} packets saved to {name}")