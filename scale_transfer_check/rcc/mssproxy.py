"""ssh ProxyCommand: TCP relay to host:port with the segment size capped (path drops jumbo packets).
usage: ssh -o ProxyCommand="python mssproxy.py %h %p" ..."""
import os, select, socket, sys
host, port = sys.argv[1], int(sys.argv[2])
mss = int(sys.argv[3]) if len(sys.argv) > 3 else 1400
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.setsockopt(socket.IPPROTO_TCP, socket.TCP_MAXSEG, mss)
s.connect((host, port))
fi, fo = sys.stdin.fileno(), sys.stdout.fileno()
open_in = True
while True:
    r, _, _ = select.select([s] + ([fi] if open_in else []), [], [])
    if fi in r:
        d = os.read(fi, 65536)
        if d: s.sendall(d)
        else:
            open_in = False
            try: s.shutdown(socket.SHUT_WR)
            except OSError: pass
    if s in r:
        d = s.recv(65536)
        if not d: break
        while d: d = d[os.write(fo, d):]
