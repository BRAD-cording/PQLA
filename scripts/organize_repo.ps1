# Move one-off session fixers into scripts/_worklog so the repo root stays legible.
Set-Location "D:\Harness\pqqp-overlap"
New-Item -ItemType Directory -Force -Path "scripts\_worklog" | Out-Null

$patterns = @(
    'fix_*.py', 'verify_refs_batch*.py', 'verify_arxiv_batch.py', 'resync_claims.py',
    'rewrite_refs.py', 'rewrite_related.py', 'add_refs2.py', 'add_section_intros.py',
    'final_polish.py', 'revise_structure.py', 'fix_boosters2.py', 'check_structure.py',
    'check_compliance.py', 'show_overfull.py', 'find_tex_error.py', 'inspect_tex.py',
    'inject_pandoc_macros.py', 'prepare_repo.ps1', 'fetch_snjnl*.sh', 'fix_claims*.py',
    'make_svc_table.py', 'rescale_fig*.*', 'run_when_free.py', 'probe_*.py', 'bisect_abstract.py',
    'tex_tighten.py', 'tex_twocol.py'
)

$moved = 0
foreach ($p in $patterns) {
    Get-ChildItem -Path "scripts" -Filter $p -File -ErrorAction SilentlyContinue | ForEach-Object {
        Move-Item $_.FullName "scripts\_worklog\" -Force
        $moved++
    }
}
Write-Host "moved $moved one-off scripts -> scripts/_worklog/"
Write-Host "remaining in scripts/:"
Get-ChildItem "scripts" -File | Select-Object -ExpandProperty Name
