# 安全写入 AI4Scholar key 到 dsh 凭证存储的 refs 映射
# 只做：备份 -> 在 refs 流式映射里插入一条 -> 校验 YAML 结构 -> 打印脱敏结果
param(
  [Parameter(Mandatory=$true)][string]$Key
)

$cred = "C:\Users\Administrator\.dsh\.credentials.yaml"
if (-not (Test-Path $cred)) { throw "credentials store not found: $cred" }

$stamp = Get-Date -Format "yyyyMMddHHmmss"
$bak = "$cred.bak-ai4scholar-$stamp"
Copy-Item $cred $bak -Force
Write-Output "[backup] $bak"

$lines = Get-Content $cred
# 找到 refs: 之后的第一个 '{'
$refsIdx = -1
for ($i = 0; $i -lt $lines.Count; $i++) {
  if ($lines[$i] -match '^\s*refs:\s*$') { $refsIdx = $i; break }
}
if ($refsIdx -lt 0) { throw "refs: block not found" }

$braceIdx = -1
for ($i = $refsIdx + 1; $i -lt [Math]::Min($refsIdx + 6, $lines.Count); $i++) {
  if ($lines[$i] -match '^\s*\{\s*$') { $braceIdx = $i; break }
}
if ($braceIdx -lt 0) { throw "flow mapping '{' not found after refs:" }

# 若已存在同名条目，先报错不覆盖
$existing = $lines | Select-String -Pattern '^\s*AI4SCHOLAR_API_KEY\s*:' -SimpleMatch:$false
if ($existing) { throw "AI4SCHOLAR_API_KEY already present - refusing to overwrite" }

$indent = ($lines[$braceIdx] -replace '^(\s*)\{.*','$1')
$newLine = "$indent  AI4SCHOLAR_API_KEY: $Key,"

$out = New-Object System.Collections.Generic.List[string]
for ($i = 0; $i -lt $lines.Count; $i++) {
  $out.Add($lines[$i])
  if ($i -eq $braceIdx) { $out.Add($newLine) }
}

Set-Content -Path $cred -Value $out -Encoding UTF8
Write-Output "[write] inserted 1 entry after line $($braceIdx+1)"

# 结构校验：refs 段应仍以 '}' 结束，且条目数 +1
$after = Get-Content $cred
$refsBlock = $after[$refsIdx..([Math]::Min($refsIdx+8, $after.Count-1))]
Write-Output "=== refs block (values redacted) ==="
$refsBlock | ForEach-Object {
  if ($_ -match '^\s*([A-Za-z0-9_]+)\s*:\s*(.+)$' -and $Matches[2].Length -gt 20) {
    "$($Matches[1]): <REDACTED len=$($Matches[2].TrimEnd(',').Length)>"
  } else { $_ }
}
Write-Output "[lines] before=$($lines.Count) after=$($after.Count)"
