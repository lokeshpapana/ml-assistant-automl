# Test-process-only network guard; not part of the source handoff.
import errno
import ipaddress
import socket

def allowed(host):
    if host is None or host in ("localhost", b"localhost"):
        return True
    try:
        return ipaddress.ip_address(host.decode() if isinstance(host, bytes) else host).is_loopback
    except (ValueError, TypeError):
        return False

getaddrinfo = socket.getaddrinfo
def local_dns(host, *args, **kwargs):
    if not allowed(host):
        raise socket.gaierror(errno.EAI_NONAME if hasattr(errno, "EAI_NONAME") else -2, "Offline test: external DNS disabled")
    return getaddrinfo(host, *args, **kwargs)
socket.getaddrinfo = local_dns

connect = socket.socket.connect
connect_ex = socket.socket.connect_ex
def local_connect(sock, address):
    if sock.family in (socket.AF_INET, socket.AF_INET6) and not allowed(address[0]):
        raise OSError(errno.EPERM, "Offline test: external network disabled")
    return connect(sock, address)
def local_connect_ex(sock, address):
    if sock.family in (socket.AF_INET, socket.AF_INET6) and not allowed(address[0]):
        return errno.EPERM
    return connect_ex(sock, address)
socket.socket.connect = local_connect
socket.socket.connect_ex = local_connect_ex
