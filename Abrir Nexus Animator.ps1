$ErrorActionPreference = 'Stop'
$url = 'http://127.0.0.1:8765/'
function Test-Viewer {
    try {
        $result = Invoke-WebRequest -Uri (${url} + 'versions') -UseBasicParsing -TimeoutSec 2
        return ($result.StatusCode -eq 200 -and $result.Content.TrimStart().StartsWith('['))
    } catch { return $false }
}
try {
    if (-not (Test-Viewer)) {
        $env:MVP_ROOT = $PSScriptRoot
        $exe = Join-Path $PSScriptRoot 'engine-rs\target\release\mvp.exe'
        if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) { throw 'Compile o Nexus Animator em modo release antes de abrir. Veja README.md.' }
        Start-Process -FilePath $exe -ArgumentList 'serve','--addr','127.0.0.1:8765' -WorkingDirectory $PSScriptRoot -WindowStyle Hidden
        $ready = $false
        for ($i = 0; $i -lt 15; $i++) {
            if (Test-Viewer) { $ready = $true; break }
            Start-Sleep -Milliseconds 250
        }
        if (-not $ready) { throw 'O servidor do viewer nao respondeu na porta 8765.' }
    }
    Start-Process $url
} catch {
    Add-Type -AssemblyName System.Windows.Forms
    [void][System.Windows.Forms.MessageBox]::Show($_.Exception.Message,'Nexus Animator')
    exit 1
}