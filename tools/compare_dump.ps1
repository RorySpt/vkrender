# Compares two dump PNGs texel by texel.
#
# The engine's dumps are ordinary 8-bit RGBA PNGs whose four bytes per texel are the raw bytes
# of one texel of the image they came from. Two modes, because the payloads differ in kind:
#
#   (default)  the four bytes are one 32-bit value -- a depth, or a distance in the Hi-Z
#              pyramid -- so a texel difference is a real quantity and is reported as one. Use
#              this for --dump-depth, --dump-shadow-map and --dump-hiz.
#   -Bytes     the four bytes are four independent 8-bit channels (--dump-color), or two 16-bit
#              halves (--dump-velocity). There is no float to subtract, so the comparison is
#              exact and the reported number is the largest single-channel difference. The
#              default mode must NOT be used here: a colour texel whose bytes happen to form a
#              NaN decodes unequal to itself, which reads as a difference that is not there.
param(
    [Parameter(Mandatory = $true)][string]$Reference,
    [Parameter(Mandatory = $true)][string]$Test,
    [double]$Threshold = 0.01,
    [switch]$Bytes
)

Add-Type -AssemblyName System.Drawing

# A missing or empty dump is an error, not an empty comparison. This used to fall through to
# the summary line with zero texels, which printed "differing=0 (NaN%)" -- indistinguishable
# from a perfect match, and it cost an afternoon: a run whose dump directory had been deleted
# wrote nothing, exited on the failed write, and every comparison against the missing file
# reported a clean zero.
function Read-Map([string]$path)
{
    if (-not (Test-Path -LiteralPath $path))
    {
        Write-Error "no such dump: $path" -ErrorAction Continue
        exit 1
    }
    $item = Get-Item -LiteralPath $path
    if ($item.Length -eq 0)
    {
        Write-Error "empty dump: $path" -ErrorAction Continue
        exit 1
    }
    $image = [System.Drawing.Image]::FromFile($item.FullName)
    $bitmap = New-Object System.Drawing.Bitmap $image
    $data = New-Object 'System.Byte[]' ($bitmap.Width * $bitmap.Height * 4)
    $i = 0
    for ($y = 0; $y -lt $bitmap.Height; $y++)
    {
        for ($x = 0; $x -lt $bitmap.Width; $x++)
        {
            $p = $bitmap.GetPixel($x, $y)
            $data[$i++] = $p.R
            $data[$i++] = $p.G
            $data[$i++] = $p.B
            $data[$i++] = $p.A
        }
    }
    $result = @{width = $bitmap.Width; height = $bitmap.Height; bytes = $data}
    $bitmap.Dispose()
    $image.Dispose()
    return $result
}

$refMap = Read-Map $Reference
$testMap = Read-Map $Test
if ($refMap.width -ne $testMap.width -or $refMap.height -ne $testMap.height)
{
    Write-Output "size mismatch: $($refMap.width)x$($refMap.height) vs $($testMap.width)x$($testMap.height)"
    exit 1
}

$texels = $refMap.width * $refMap.height
$differing = 0
$beyond = 0
$maxDelta = 0.0
$sumDelta = 0.0

for ($t = 0; $t -lt $texels; $t++)
{
    $a = $refMap.bytes[$t * 4]
    $b = $refMap.bytes[$t * 4 + 1]
    $c = $refMap.bytes[$t * 4 + 2]
    $g = $refMap.bytes[$t * 4 + 3]
    $d = $testMap.bytes[$t * 4]
    $e = $testMap.bytes[$t * 4 + 1]
    $f = $testMap.bytes[$t * 4 + 2]
    $h = $testMap.bytes[$t * 4 + 3]
    if ($a -eq $d -and $b -eq $e -and $c -eq $f -and $g -eq $h) { continue }
    $differing++
    if ($Bytes)
    {
        $delta = [Math]::Max([Math]::Max([Math]::Abs($a - $d), [Math]::Abs($b - $e)), `
                             [Math]::Max([Math]::Abs($c - $f), [Math]::Abs($g - $h)))
    }
    else
    {
        $va = [System.BitConverter]::ToSingle([byte[]]@($a, $b, $c, $g), 0)
        $vb = [System.BitConverter]::ToSingle([byte[]]@($d, $e, $f, $h), 0)
        $delta = [Math]::Abs($va - $vb)
    }
    $sumDelta += $delta
    if ($delta -gt $maxDelta) { $maxDelta = $delta }
    if ($delta -gt $Threshold) { $beyond++ }
}

$share = 100.0 * $differing / $texels
$mean = if ($differing -gt 0) { $sumDelta / $differing } else { 0.0 }
$unit = if ($Bytes) { "max_channel_delta" } else { "max_delta" }
Write-Output ("{0} vs {1}: texels={2} differing={3} ({4:F4}%) beyond_{5}={6} {7}={8} mean_delta_of_differing={9:F4}" -f `
    (Split-Path $Reference -Leaf), (Split-Path $Test -Leaf), $texels, $differing, $share, $Threshold, $beyond, $unit, $maxDelta, $mean)
