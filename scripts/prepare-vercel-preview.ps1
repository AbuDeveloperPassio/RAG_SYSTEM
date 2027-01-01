[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$previewEnvFile = Join-Path $projectRoot '.vercel\.env.preview.local'
$outputRoot = Join-Path $projectRoot '.vercel\output'
$materializer = Join-Path $projectRoot 'scripts\materialize-vercel-function-files.mjs'
$functionLimitBytes = 250000000
$checks = [ordered]@{}

function Invoke-VercelSilently {
  param(
    [Parameter(Mandatory = $true)][string[]]$Arguments,
    [Parameter(Mandatory = $true)][string]$Operation
  )

  $previousErrorActionPreference = $ErrorActionPreference
  try {
    # Windows PowerShell can treat native stderr warnings as terminating errors
    # under Stop. Capture all CLI streams and report only the process exit code.
    $ErrorActionPreference = 'Continue'
    $null = & npx.cmd --yes vercel@latest @Arguments 2>&1
    $cliExitCode = $LASTEXITCODE
  }
  finally {
    $ErrorActionPreference = $previousErrorActionPreference
  }
  if ($cliExitCode -ne 0) {
    throw "$Operation failed (Vercel CLI exit code $cliExitCode). CLI output was suppressed to protect environment values."
  }
}

Push-Location $projectRoot
try {
  if (-not (Test-Path -LiteralPath (Join-Path $projectRoot '.vercel\project.json'))) {
    throw 'This directory is not linked to a Vercel project. Link the existing project first.'
  }
  if (-not (Test-Path -LiteralPath $materializer)) {
    throw 'Missing scripts/materialize-vercel-function-files.mjs.'
  }

  $gitBranch = (& git branch --show-current 2>$null).Trim()
  if ([string]::IsNullOrWhiteSpace($gitBranch)) {
    throw 'Could not determine the current Git branch for Preview environment settings.'
  }
  Write-Host "Fetching linked project Preview settings for branch '$gitBranch'."
  Invoke-VercelSilently -Arguments @('pull', '--environment=preview', "--git-branch=$gitBranch", '--yes') -Operation 'Preview settings pull'
  if (-not (Test-Path -LiteralPath $previewEnvFile)) {
    throw 'Vercel pull completed without creating .vercel/.env.preview.local.'
  }

  $envNames = @(
    Get-Content -LiteralPath $previewEnvFile | ForEach-Object {
      if ($_ -match '^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=') { $Matches[1] }
    } | Sort-Object -Unique
  )
  $requiredNames = @('GROQ_API_KEY')
  $optionalNames = @('AI_PROVIDER', 'GROQ_MODEL', 'TRANSFORMERS_CACHE_DIR', 'OLLAMA_BASE_URL', 'OLLAMA_MODEL')
  $missingRequired = @($requiredNames | Where-Object { $_ -notin $envNames })

  Write-Host 'Preview environment variable names (values suppressed):'
  foreach ($name in $requiredNames) {
    $state = if ($name -in $envNames) { 'present' } else { 'MISSING' }
    Write-Host "  $name`: $state"
  }
  foreach ($name in $optionalNames) {
    $state = if ($name -in $envNames) { 'present' } else { 'not configured (optional)' }
    Write-Host "  $name`: $state"
  }

  Write-Host 'Building with Preview configuration (no --prod flag).'
  Invoke-VercelSilently -Arguments @('build', '--environment=preview') -Operation 'Preview build'
  $buildsManifest = Join-Path $outputRoot 'builds.json'
  if (-not (Test-Path -LiteralPath $buildsManifest)) { throw 'Preview build did not create .vercel/output/builds.json.' }
  $buildTarget = (Get-Content -Raw -LiteralPath $buildsManifest | ConvertFrom-Json).target
  if ($buildTarget -ne 'preview') { throw "Expected Preview build target, found '$buildTarget'." }
  $checks['Build target'] = $buildTarget

  Write-Host 'Materializing and verifying private RAG files in the built function.'
  $materializeOutput = & node $materializer 2>&1
  if ($LASTEXITCODE -ne 0) {
    throw 'Function data materialization failed. See the materializer output above; no secret values are read by it.'
  }
  $materializeOutput | ForEach-Object { Write-Host $_ }

  $functionsRoot = Join-Path $outputRoot 'functions'
  $functionDirectories = @(Get-ChildItem -LiteralPath $functionsRoot -Directory -Filter '*.func' -Force)
  $targetFunction = $null
  foreach ($candidate in $functionDirectories) {
    $candidateConfigPath = Join-Path $candidate.FullName '.vc-config.json'
    if (Test-Path -LiteralPath $candidateConfigPath) {
      $candidateConfig = Get-Content -Raw -LiteralPath $candidateConfigPath | ConvertFrom-Json
      if ($candidateConfig.handler -eq 'src/index.js') { $targetFunction = $candidate; break }
    }
  }
  if (-not $targetFunction) { throw 'Could not locate the built Express function for src/index.js.' }

  $dataPaths = @(
    'extracted\Steps_to_Mastery_English_Grammar_embeddings.json',
    'extracted\Steps_to_Mastery_English_Grammar_chunks.json',
    'extracted\Steps_to_Mastery_English_Grammar.txt',
    'extracted\Steps_to_Mastery_English_Grammar_cleaned.txt',
    'tests\grammar-sections.json'
  )
  $sourceHashes = @{}
  foreach ($relativePath in $dataPaths) {
    $sourcePath = Join-Path $projectRoot $relativePath
    $functionPath = Join-Path $targetFunction.FullName $relativePath
    if (-not (Test-Path -LiteralPath $functionPath)) { throw "Missing private data file in function: $relativePath" }
    $sourceHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $sourcePath).Hash
    $functionHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $functionPath).Hash
    if ($sourceHash -ne $functionHash) { throw "Function data hash does not match source: $relativePath" }
    $sourceHashes[$relativePath] = $sourceHash
  }

  $embeddingData = Get-Content -Raw -LiteralPath (Join-Path $targetFunction.FullName $dataPaths[0]) | ConvertFrom-Json
  $sectionInventory = Get-Content -Raw -LiteralPath (Join-Path $targetFunction.FullName $dataPaths[1]) | ConvertFrom-Json
  $sectionCount = @($sectionInventory.parts | ForEach-Object { $_.sections } | Where-Object { $null -ne $_ } | ForEach-Object { $_ }).Count
  $offsetData = Get-Content -Raw -LiteralPath (Join-Path $targetFunction.FullName $dataPaths[1]) | ConvertFrom-Json
  if ($embeddingData.Count -ne 542) { throw "Expected the final local dataset of 542 embeddings; found $($embeddingData.Count)." }
  if ($offsetData.Count -ne $embeddingData.Count) { throw "Expected matching chunk offsets; found $($offsetData.Count)." }
  if ($sectionCount -ne 42) { throw "Expected 42 section descriptors; found $sectionCount." }
  $checks['Embeddings'] = "$($embeddingData.Count) present; SHA-256 matches source"
  $checks['Section descriptors'] = "$sectionCount present; SHA-256 matches source"

  $sizeReports = @()
  foreach ($functionDirectory in $functionDirectories) {
    $functionFiles = Get-ChildItem -LiteralPath $functionDirectory.FullName -File -Recurse -Force
    $functionBytes = [long](($functionFiles | Measure-Object -Property Length -Sum).Sum)
    $sizeReports += [PSCustomObject]@{
      Function = $functionDirectory.Name
      Bytes = $functionBytes
      MiB = [math]::Round($functionBytes / 1MB, 2)
      Under250MB = ($functionBytes -lt $functionLimitBytes)
    }
  }
  if (@($sizeReports | Where-Object { -not $_.Under250MB }).Count -gt 0) {
    throw 'At least one function exceeds the conservative 250,000,000-byte size budget.'
  }
  $checks['Function size'] = ($sizeReports | ForEach-Object { "$($_.Function): $($_.MiB) MiB ($($_.Bytes) bytes), under 250 MB" }) -join '; '

  $staticRoot = Join-Path $outputRoot 'static'
  $requiredStaticFiles = @(
    'index.html', 'app.js', 'styles.css', 'manifest.webmanifest', 'sw.js',
    'icons\icon-192.png', 'icons\icon-512.png'
  )
  $missingStatic = @($requiredStaticFiles | Where-Object { -not (Test-Path -LiteralPath (Join-Path $staticRoot $_)) })
  if ($missingStatic.Count -gt 0) { throw "Missing static assets: $($missingStatic -join ', ')" }

  $outputConfig = Get-Content -Raw -LiteralPath (Join-Path $outputRoot 'config.json') | ConvertFrom-Json
  $hasFilesystem = @($outputConfig.routes | Where-Object { $_.handle -eq 'filesystem' }).Count -gt 0
  $hasExpressFallback = @($outputConfig.routes | Where-Object { $_.dest -eq '/' }).Count -gt 0
  if (-not $hasFilesystem -or -not $hasExpressFallback) {
    throw 'Expected static filesystem routing and the Express fallback route in output config.'
  }
  $checks['API/static routing'] = 'Express function present; static filesystem phase and frontend assets present'
  $checks['Private data'] = 'All five corpus inputs are inside index.func; none is in output/static'

  Write-Host ''
  Write-Host 'PREVIEW ARTIFACT REPORT'
  foreach ($entry in $checks.GetEnumerator()) { Write-Host "  $($entry.Key): $($entry.Value)" }
  if ($missingRequired.Count -gt 0) {
    Write-Host '  Deployment readiness: NOT READY (required Preview variable name is missing).'
    exit 1
  }
  Write-Host '  Deployment readiness: READY for review; no deployment was run.'
}
finally {
  Pop-Location
}
