# Prepare the PQLA repository: move the new README into place, keep the old one
# as history, then create the initial commit.
Set-Location "D:\Harness\pqqp-overlap"

# 1) preserve the original (TMLR-era) README as history
if (Test-Path "README.md") {
    New-Item -ItemType Directory -Force -Path "docs\history" | Out-Null
    Copy-Item "README.md" "docs\history\README-pqqp-overlap-original.md" -Force
    Write-Host "archived original README -> docs/history/"
}

# 2) install the repository README and citation metadata
Copy-Item "docs\repo\README.md" "README.md" -Force
Copy-Item "docs\repo\CITATION.cff" "CITATION.cff" -Force
Write-Host "installed README.md and CITATION.cff"

# 3) initialise git
if (-not (Test-Path ".git")) {
    git init -q
    git branch -M main
}
git remote remove origin 2>$null
git remote add origin https://github.com/BRAD-cording/PQLA.git
Write-Host "remote: $(git remote get-url origin)"

# 4) stage and report what will be committed
git add -A
$staged = git diff --cached --name-only
Write-Host ""
Write-Host "staged files: $($staged.Count)"
$staged | Group-Object { ($_ -split '[\\/]')[0] } |
    Sort-Object Count -Descending |
    Select-Object -First 10 |
    ForEach-Object { "{0,-16} {1}" -f $_.Name, $_.Count }

# 5) size guard
$bytes = 0
foreach ($f in $staged) {
    if (Test-Path $f) { $bytes += (Get-Item $f).Length }
}
Write-Host ""
Write-Host ("staged payload: {0:N1} MB" -f ($bytes / 1MB))
