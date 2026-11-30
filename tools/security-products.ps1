# Read-only: which firewall / antivirus products Windows reports, and McAfee services. Writes secdiag.log.
$out = Join-Path (Split-Path -Parent $PSScriptRoot) 'secdiag.log'
& {
    "secdiag $(Get-Date)"
    "`r`n===== Firewall products (Security Center) ====="
    Get-CimInstance -Namespace root/SecurityCenter2 -ClassName FirewallProduct -ErrorAction SilentlyContinue |
        ForEach-Object { "{0}  state=0x{1:X6}  exe={2}" -f $_.displayName, $_.productState, $_.pathToSignedReportingExe }
    "`r`n===== Antivirus products ====="
    Get-CimInstance -Namespace root/SecurityCenter2 -ClassName AntiVirusProduct -ErrorAction SilentlyContinue |
        ForEach-Object { "{0}  state=0x{1:X6}" -f $_.displayName, $_.productState }
    "`r`n===== McAfee services ====="
    Get-Service -ErrorAction SilentlyContinue | Where-Object { $_.DisplayName -match 'McAfee|Trellix' } |
        Select-Object Status, Name, DisplayName | Format-Table -AutoSize | Out-String -Width 200
    "`r`n===== Windows Defender Firewall service ====="
    Get-Service mpssvc -ErrorAction SilentlyContinue | Select-Object Status, Name, DisplayName | Format-Table -AutoSize | Out-String
    "`r`n===== Active firewall store profile settings ====="
    Get-NetFirewallProfile -PolicyStore ActiveStore -ErrorAction SilentlyContinue |
        Select-Object Name, Enabled, DefaultInboundAction | Format-Table -AutoSize | Out-String
    "`r`n===== Block rules (inbound, enabled) mentioning python or 8000 ====="
    Get-NetFirewallRule -PolicyStore ActiveStore -Direction Inbound -Action Block -Enabled True -ErrorAction SilentlyContinue |
        ForEach-Object {
            $a = $_ | Get-NetFirewallApplicationFilter; $p = $_ | Get-NetFirewallPortFilter
            if (($a.Program -match 'python') -or ($p.LocalPort -contains '8000')) { "{0} | {1} | {2} | {3}" -f $_.DisplayName, $_.Profile, $a.Program, ($p.LocalPort -join ',') }
        }
    "(end)"
} *>&1 | Out-File -FilePath $out -Encoding utf8 -Width 200
