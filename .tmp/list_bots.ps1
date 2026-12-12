$bots = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*bot.py*' }
foreach ($b in $bots) {
  Write-Output ("PID=" + $b.ProcessId + " | " + $b.CommandLine.Substring(0, [Math]::Min(140, $b.CommandLine.Length)))
}
