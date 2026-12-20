# Watch Cup Stacking from Windows

Open **[the camera viewer](http://127.0.0.1:8765/)** through Orca or an SSH
forward. The Linux viewer reads the latest JPEG and an optional controller
label. It does not launch Isaac Sim, control the robot, record a dataset, or use
a GPU. The simulator must be publishing frames for the page to show motion.

## Start the viewer on lab-6000

Use the main checkout after integration. Run these checks first.

```bash
cd /home/shuzen001/PHYAI-final
export CUP_LIVE_PATH="$PWD/outputs/live/current.jpg"
ss -lnt 'sport = :8765'
```

If a listener already exists, check its status before starting another copy.
Leave unrelated services running. With the port free, start this viewer in its
own persistent session.

```bash
tmux new-session -d -s cup-view -c "$PWD" \
    env "CUP_LIVE_PATH=$CUP_LIVE_PATH" "$PWD/.venv/bin/python" scripts/cup_view/server.py
```

```bash
ss -lnt 'sport = :8765'
curl --noproxy '*' -fsS http://127.0.0.1:8765/status.json
```

Expect a listener on **127.0.0.1:8765** and JSON with `"service": "cup-view"`.
A missing JPEG gives `"state": "waiting"` while the HTTP service stays up.
For foreground use run `.venv/bin/python scripts/cup_view/server.py`. The
defaults are `--fps 15` for the maximum frame rate and `--stale-after 5` for
the maximum frame age in seconds.
To inspect or stop the detached viewer, run `tmux attach -t cup-view`. Press
**Ctrl+B**, then **D** to detach or **Ctrl+C** to stop only the viewer.

The server has no login. Local users on either endpoint can reach its loopback
port. Use only trusted hosts and keep both ends on IPv4 loopback. Do not publish
port 8765, use `ssh -g`, or open a firewall port.

## Connect from Windows

Choose one route. Both use the same read-only page.

**Orca desktop.** If the connected Windows desktop forwards remote localhost
URLs, open the page from the lab-6000 Orca terminal.

```bash
orca tab create --url http://127.0.0.1:8765/ --focus
```

The Windows Orca desktop displayed the temporary viewer through this route
in a captured screenshot. Automatic forwarding depends on the attached desktop.
A host-only `--headless` tab is invisible on Windows. Use the SSH option if
automatic forwarding is absent or the tab cannot load the page.

**Windows PowerShell.** From a local checkout, use Windows OpenSSH and the
[launcher](../scripts/cup_view/watch.ps1). The default uses the configured
`lab-6000` SSH alias. Verify any new SSH host key with the lab before accepting it.

```powershell
Get-Command ssh.exe
.\scripts\cup_view\watch.ps1
```

With only a remote checkout, copy just the launcher after integration.

```powershell
scp.exe lab-6000:/home/shuzen001/PHYAI-final/scripts/cup_view/watch.ps1 .\watch.ps1
.\watch.ps1
```

If the alias is unavailable, use the explicit SSH endpoint instead.

```powershell
scp.exe -P 728 shuzen001@140.117.73.162:/home/shuzen001/PHYAI-final/scripts/cup_view/watch.ps1 .\watch.ps1
.\watch.ps1 -Direct
```

The launcher waits for the viewer's status response before opening a browser.
Keep PowerShell running. Use `-NoBrowser` for manual navigation or
`-LocalPort 8766` if Windows port 8765 is occupied, then browse to
[the alternate local port](http://127.0.0.1:8766/). The lab port stays 8765.
After a working connection drops, the launcher retries SSH up to three times.
Press **Ctrl+C** to stop forwarding. Rerun the launcher after a prolonged
outage. A separate remote tmux session keeps running when Windows disconnects.

If local policy prevents running scripts, run one of these commands in Windows
PowerShell, keep it open and browse to [the viewer](http://127.0.0.1:8765/).
Restart the command manually after a disconnect.

```powershell
ssh.exe -N -T -o ExitOnForwardFailure=yes -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -L 127.0.0.1:8765:127.0.0.1:8765 lab-6000
# Direct alternative
ssh.exe -N -T -o ExitOnForwardFailure=yes -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -L 127.0.0.1:8765:127.0.0.1:8765 -p 728 shuzen001@140.117.73.162
```

## Publish and verify the camera feed

Set `CUP_LIVE_PATH` to the **same absolute filename in both processes**. A
new tmux session or shell does not inherit later exports from another shell.
The viewer defaults to its checkout's `outputs/live/current.jpg`. Relative
overrides resolve against the viewer's working directory.

- The [state machine](data_collection.md) and [ACT rollout](rollout.md) need
  the project camera export hook. Use one producer at a time with
  `--headless --enable_cameras --livestream 0`. The stock upstream scripts
  alone do not publish JPEGs. Disable the exporter for batch jobs that do not
  need preview frames.
- Publish a complete JPEG to a temporary file beside the destination, close
  it and call `os.replace(tmp, destination)`. Never overwrite a JPEG in
  place. The reader checks the file size (up to 8 MiB) and JPEG start/end
  markers and forwards the bytes without re-encoding. It skips unchanged
  files and intermediate frames when the producer is faster.
- Optionally publish a matching UTF-8 text file, normally
  `outputs/live/current.txt`, with the controller and run ID on the first line,
  e.g. `State machine | demo-01` or `ACT | rollout-01`. Replace or remove old
  labels when switching runs. The viewer reads up to 512 bytes and displays
  the label as plain text. Missing labels are allowed. Both files must be
  regular files. The viewer ignores symlinks.

| What you see | What to check |
|---|---|
| Waiting | Confirm the producer has started and both processes use the same file. |
| Live | Check the controller label, moving arm and changing cup positions after reset. The age is time since the file changed on the server. |
| Stale | The last frame expired. Check the simulator log and `stat "$CUP_LIVE_PATH"`. The page hides the old image and resumes on new frames. |
| Frame unavailable | Check file permissions, JPEG completeness, size and atomic replacement. A timestamp more than one second in the future is invalid. |
| Disconnected or reconnecting | Check the tunnel and `/status.json` on both ends. The page retries automatically. A working SSH connection alone does not establish that the remote server is running. |

For diagnostics, use `Invoke-RestMethod http://127.0.0.1:8765/status.json`
on Windows. The page polls this endpoint about once a second. A fresh JPEG
is available at `/current.jpg` and raw MJPEG at `/stream.mjpg`. Both return
HTTP 503 with a one-second retry hint when no fresh image exists. An active
MJPEG response ends when frames expire or disappear. Direct consumers must
reopen the stream. The browser page also recovers if only the MJPEG
connection stalls.

**Acceptance.** Verify the classroom, arm, blue and pink cups, continuous
pickup, transfer, release and reset from Windows. Capture evidence with the
controller, experiment ID, seed and, for ACT, checkpoint. Compare each attempt
to the state machine's success log or the official rollout JSONL. Check ACT
independently. A live image alone cannot establish stacking success.

## Why the NVIDIA client needs a separate route

The installed simulator is Isaac Sim 5.1.0 (pip package 5.1.0.0).
[NVIDIA's 5.1 download table](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/download.html#latest-release)
pairs it with [Isaac Sim WebRTC Streaming Client 1.1.5 for Windows x64](https://downloads.isaacsim.nvidia.com/isaacsim-webrtc-streaming-client-1.1.5-windows-x64.exe).
The [5.1 livestream guide](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/manual_livestream_clients.html)
requires NVENC, **TCP 49100** signaling and **UDP 47998** media. It recommends
the same network and supports a single streaming method and client per
instance. Review the linked NVIDIA license before downloading.

On 2026-12-20, `ip -brief -4 address` and `ip -4 route` on lab-6000 showed
the campus address `140.117.73.162/24`, loopback and Docker's
`172.17.0.1/16` bridge. The bridge is local to the container network. No
Windows-reachable private LAN/VPN route was established. The host had TCP
728 listening for SSH and no TCP 49100 or UDP 47998 listener at inspection.
Checks of the package list, executable search path and usual install locations
found no NoMachine, Amazon DCV or TurboVNC/VirtualGL installation. Windows
routing, NAT and firewall policy remain unverified.

The name `lab-6000` may resolve only inside OpenSSH.
[OpenSSH local forwarding](https://man.openbsd.org/ssh.1#L) carries TCP.
Forwarding 49100 alone cannot carry UDP media. A successful
[Windows TCP check](https://learn.microsoft.com/en-us/powershell/module/nettcpip/test-netconnection)
also leaves UDP untested. Keep native WebRTC disabled on this public route.
Do not expose the campus address as an unauthenticated Kit endpoint.

### Native WebRTC checks for an approved private network

1. Confirm an isolated private route and restricted listeners before opening
   Kit streaming. Both course entry points use Isaac Lab `AppLauncher`
   (checkout `4df6560e1`). Its default `--livestream -1` reads `LIVESTREAM`.
   Use `0` to disable streaming explicitly. Mode `2` selects private WebRTC,
   enables `omni.services.livestream.nvcf` and runs headless with the viewport.
   This mode alone provides no interface access control. Mode `1` adds
   `PUBLIC_IP` as the advertised endpoint and sets port 49100. Avoid it here.
2. Check the actual task process and camera renders, then Kit logs for
   encoder initialization and streaming errors. The installed
   `SimulationApp` passes the launcher arguments to Kit with `--no-window`
   in headless mode. Starting the standalone streaming experience only
   checks Kit. Verify the actual cup task separately.
3. Inspect `ss -lntu` and the session logs. Installed
   `omni.kit.livestream.webrtc` 7.0.0 configures WebSocket signaling on
   49100. The `omni.services.livestream.nvcf` 7.2.0 manifest also lists
   `fixedHostPort=0`, host port bounds 47998–48020 and HTTP service port
   8011. Confirm the negotiated UDP port at runtime. These defaults do
   not justify opening a port range or the auxiliary HTTP service.
4. On the trusted Windows network, set `$privateLabIp` to the approved address.
   Run `Test-NetConnection -ComputerName $privateLabIp -Port 49100`.
   Enter that verified private IP in the
   NVIDIA client and select **Connect**. Confirm actual moving video and
   media traffic separately. For a blank view check the selected route,
   filtering in both directions, NVENC errors and existing clients, then
   try **View → Reload**. Return to the SSH camera viewer if UDP is blocked.

## CPU verification

From the repository root, run `.venv/bin/python -m pytest -q tests/test_cup_view.py`.
Tests bind ephemeral loopback ports and use synthetic JPEGs. During development,
headless Chrome also displayed changing frames, hid stale images and recovered
after a server restart. PowerShell 7.4.20 on Linux exercised both launcher
routes with a mock `ssh.exe`, including a dropped tunnel and Ctrl+C cleanup.
These checks leave the integrated Windows viewer, Windows OpenSSH login,
native WebRTC media and real simulator behavior for end-to-end acceptance.

## Integrated acceptance on lab-6000 and Windows

The coordinator subsequently verified both official entry points on Windows in the connected Orca browser. The server binds only to loopback and the renderer remains headless. Consecutive frames show the scene, robot, both cups and moving wrist. The state machine reached the task geometry. The 10-step ACT smoke checkpoint timed out on both trials. Windows screenshots are under `outputs/coord/orca-shot*.jpg` and a 10-second, 300-frame NVENC clip is under `outputs/coord/state-machine-seed73.mp4`. Closing the client leaves the detached producer and server running. Restarting the viewer alone during E1 restored the camera without interrupting collection. Windows OpenSSH outside Orca, an actual VPN route and the native WebRTC client remain unverified.

A separate [saved-trials page](http://127.0.0.1:8765/recordings) plays short, labeled recordings. The Win32 browser decoded both H.264 examples at 1280 × 480, with 10 and 20 seconds of simulation time. The player reports "Recorded" even while the live camera is disconnected. Files are optional and local. Only named recordings with matching captions are served from the same directory as current.jpg. No directory listing, upload or simulator control is provided.

### Aggregate readings

The standard live-frame path also enables `/metrics.json`. The camera page reads it every 10 seconds. It exposes only project run labels, numeric aggregates for training and simulation, GPU index, utilization and memory usage, and free storage. Cached GPU samples can lag the video by one update. The path override mode used for standalone tests omits telemetry. Check `outputs/coord/dashboard-win.jpg` for a Windows screenshot taken during E1 training and E2 collection. Their compute processes occupied 9,130 MiB on GPU 1 and 7,393 MiB on GPU 0 respectively in `outputs/coord/parallel-formal.txt`. This endpoint has the same loopback and Host restrictions as the camera.
