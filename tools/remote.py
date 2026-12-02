"""Development SSH helper. Password is read only from BOARD_SSH_PASSWORD."""
import argparse
import os
from pathlib import Path
import sys
import paramiko

for stream in (sys.stdout, sys.stderr):
    stream.reconfigure(encoding='utf-8', errors='replace')
p = argparse.ArgumentParser()
p.add_argument('--host', default='192.168.3.120')
p.add_argument('--user', default='seeed')
p.add_argument('--command')
p.add_argument('--file', type=Path)
p.add_argument('--upload', nargs=2)
p.add_argument('--download', nargs=2)
a = p.parse_args()
c = paramiko.SSHClient()
c.load_system_host_keys()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
try:
    c.connect(a.host, username=a.user, password=os.environ.get('BOARD_SSH_PASSWORD'), timeout=15)
    if a.upload:
        with c.open_sftp() as s: s.put(*a.upload)
    status = 0
    if a.command or a.file:
        cmd = a.file.read_text(encoding='utf-8') if a.file else a.command
        _, out, err = c.exec_command(cmd)
        for line in out: print(line, end='', flush=True)
        print(err.read().decode(errors='replace'), file=sys.stderr)
        status = out.channel.recv_exit_status()
    if a.download and status == 0:
        Path(a.download[1]).parent.mkdir(parents=True, exist_ok=True)
        with c.open_sftp() as s: s.get(*a.download)
    sys.exit(status)
finally:
    c.close()
