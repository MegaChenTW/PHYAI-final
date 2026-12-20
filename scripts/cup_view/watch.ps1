# Windows PowerShell 5.1 or PowerShell 7 with Windows OpenSSH.
[CmdletBinding()]
param(
    [switch]$Direct,
    [ValidateRange(1024, 65535)][int]$LocalPort = 8765,
    [switch]$NoBrowser
)

$ErrorActionPreference = 'Stop'
$ssh = (Get-Command -Name ssh.exe -CommandType Application | Select-Object -First 1).Source
$url = "http://127.0.0.1:$LocalPort/"
$sshArgs = @(
    '-N', '-T', '-a',
    '-o', 'ExitOnForwardFailure=yes',
    '-o', 'GatewayPorts=no',
    '-o', 'ConnectTimeout=10',
    '-o', 'ServerAliveInterval=10',
    '-o', 'ServerAliveCountMax=3',
    '-L', "127.0.0.1:${LocalPort}:127.0.0.1:8765"
)
if ($Direct) {
    $sshArgs += @('-p', '728', 'shuzen001@140.117.73.162')
} else {
    $sshArgs += 'lab-6000'
}

function Test-CupViewer {
    # A local TCP listener alone does not prove that SSH can reach the viewer.
    $request = [System.Net.WebRequest]::Create("${url}status.json")
    $request.Proxy = $null
    $request.AllowAutoRedirect = $false
    $request.Timeout = 1500
    $request.ReadWriteTimeout = 1500
    $response = $null
    $reader = $null
    try {
        $response = $request.GetResponse()
        $reader = [System.IO.StreamReader]::new($response.GetResponseStream())
        $status = $reader.ReadToEnd() | ConvertFrom-Json
        return $status.service -eq 'cup-view'
    } catch {
        return $false
    } finally {
        if ($reader) { $reader.Dispose() }
        if ($response) { $response.Dispose() }
    }
}

$openBrowser = -not $NoBrowser
$retries = 0
while ($true) {
    $probe = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $LocalPort)
    try {
        $probe.Start()
    } catch {
        throw "Cannot bind 127.0.0.1:$LocalPort. Choose another local port with -LocalPort."
    } finally {
        $probe.Stop()
    }

    Write-Host "Waiting for the remote viewer at $url through SSH. Press Ctrl+C to stop."
    $tunnel = Start-Process -FilePath $ssh -ArgumentList $sshArgs -NoNewWindow -PassThru
    try {
        while (-not $tunnel.HasExited) {
            if ((Test-CupViewer) -and -not $tunnel.HasExited) {
                Write-Host "Viewer ready at $url"
                $retries = 3
                if ($openBrowser) {
                    $openBrowser = $false
                    try { Start-Process -FilePath $url }
                    catch { Write-Warning "Open $url in a browser." }
                }
                # Keep this console alive. The page handles camera and HTTP outages.
                while (-not $tunnel.HasExited) { Start-Sleep -Seconds 1 }
                break
            }
            Start-Sleep -Seconds 2
        }
        if ($retries -eq 0) {
            throw "SSH exited (code $($tunnel.ExitCode)). Check login, forwarding and the lab-6000 alias, or try -Direct."
        }
    } finally {
        if (-not $tunnel.HasExited) { $tunnel.Kill() }
        $tunnel.Dispose()
    }
    $retries--
    Write-Warning 'SSH disconnected. Reconnecting in 3 seconds.'
    Start-Sleep -Seconds 3
}
