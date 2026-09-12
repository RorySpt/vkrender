# Compares two --dump-shadow-map PNGs texel by texel.
#
# Each texel carries one depth as all four bytes of its 32-bit pattern, one per channel, so
# the compare is exact and the reported delta is a real depth difference (the cascades are
# orthographic, so a depth delta is a world-space length). Two things are reported: how many
# texels differ at all, and how many differ by more than a threshold -- the first is the
# count of texels whose nearest caster changed, the second the count that changed enough to
# matter.
param(
    [Parameter(Mandatory = $true)][string]$Reference,
    [Parameter(Mandatory = $true)][string]$Test,
    [double]$Threshold = 0.01
)

Add-Type -AssemblyName System.Drawing

function Read-Map([string]$path)
{
    $image = [System.Drawing.Image]::FromFile((Resolve-Path $path))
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
    $va = [System.BitConverter]::ToSingle([byte[]]@($a, $b, $c, $g), 0)
    $vb = [System.BitConverter]::ToSingle([byte[]]@($d, $e, $f, $h), 0)
    $delta = [Math]::Abs($va - $vb)
    $sumDelta += $delta
    if ($delta -gt $maxDelta) { $maxDelta = $delta }
    if ($delta -gt $Threshold) { $beyond++ }
}

$share = 100.0 * $differing / $texels
$mean = if ($differing -gt 0) { $sumDelta / $differing } else { 0.0 }
Write-Output ("{0} vs {1}: texels={2} differing={3} ({4:F4}%) beyond_{5}={6} max_delta={7:F4} mean_delta_of_differing={8:F4}" -f `
    (Split-Path $Reference -Leaf), (Split-Path $Test -Leaf), $texels, $differing, $share, $Threshold, $beyond, $maxDelta, $mean)
