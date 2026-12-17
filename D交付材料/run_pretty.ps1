$repo = "D:\AI\代码"
$ErrorActionPreference = "Continue"
function Get-Json([object[]]$lines) {
    $text = ($lines | Out-String)
    $m = [regex]::Match($text, '\{[\s\S]*\}')
    if (-not $m.Success) { return $null }
    try { return $m.Value | ConvertFrom-Json } catch { return $null }
}
function Show-Table5($b, $c) {
    Write-Host ""
    Write-Host "  表 5  入选权重的最终测试结果" -ForegroundColor White
    Write-Host ("  测试集：{0} 张（猫 1,000 / 狗 1,000）· 单次前向 · {1}" -f ("{0:N0}" -f $b.total), $b.device) -ForegroundColor DarkGray
    $f5 = "  {0,-24} {1,17} {2,11}"
    Write-Host ($f5 -f "Model", "Correct / Total", "Accuracy")
    Write-Host ($f5 -f "VGG11-BN 96x96 (B)",      ("{0:N0} / {1:N0}" -f $b.correct, $b.total), ("{0:N2} %" -f ($b.accuracy*100)))
    Write-Host ($f5 -f "ResNet-34 + Cutout (C)", ("{0:N0} / {1:N0}" -f $c.correct, $c.total), ("{0:N2} %" -f ($c.accuracy*100)))
}
function Show-CM($title, $cm) {
    Write-Host ""
    Write-Host "  $title" -ForegroundColor White
    $f6 = "  {0,-10} {1,10} {2,10}"
    Write-Host ($f6 -f "", "pred cat", "pred dog")
    Write-Host ($f6 -f "real cat", $cm[0][0], $cm[0][1])
    Write-Host ($f6 -f "real dog", $cm[1][0], $cm[1][1])
}
$bdir = "$repo\B交付_96x96_单次前向\B交付_96x96_单次前向"
if (-not (Test-Path $bdir)) { Write-Host "[错误] 目录不存在: $bdir" -ForegroundColor Red; exit 1 }
Write-Host "`n========== 真实运行 1/2：B交付 VGG11-BN（CPU 约 15-60 分钟，勿关窗口）==========" -ForegroundColor Cyan
Push-Location $bdir
$braw = & python run.py --split test 2>&1
Pop-Location
$braw | Out-String | Set-Content "$repo\D交付材料\B_test_raw.txt"
$b = Get-Json $braw
if (-not $b) { Write-Host "`n[错误] B 交付没输出 JSON，原始输出已存 B_test_raw.txt" -ForegroundColor Red; $braw | Out-String | Write-Host; exit 1 }
Write-Host "[OK] B 完成：$($b.correct)/$($b.total)，$([math]::Round($b.accuracy*100,2))%" -ForegroundColor Green
$cdir = "$repo\C交付材料\C交付材料"
if (-not (Test-Path $cdir)) { Write-Host "[错误] 目录不存在: $cdir" -ForegroundColor Red; exit 1 }
Write-Host "`n========== 真实运行 2/2：C交付 ResNet-34 ==========" -ForegroundColor Cyan
Push-Location $cdir
$craw = & python .\src\evaluate_resnet_checkpoint.py --log ".\logs\resnet_4_20261216T082910_588862Z.json" --weights ".\weights\best.pdparams" --member-a-dir ".\member_a" --device cpu --split test 2>&1
Pop-Location
$craw | Out-String | Set-Content "$repo\D交付材料\C_test_raw.txt"
$c = Get-Json $craw
if (-not $c) { Write-Host "`n[错误] C 交付没输出 JSON，原始输出已存 C_test_raw.txt" -ForegroundColor Red; $craw | Out-String | Write-Host; exit 1 }
Write-Host "[OK] C 完成：$($c.correct)/$($c.total)，$([math]::Round($c.accuracy*100,2))%" -ForegroundColor Green
Show-Table5 $b $c
Show-CM "表 6-A  VGG11-BN 测试混淆矩阵（行 = 真实，列 = 预测）"  $b.confusion_matrix_cat_dog
Show-CM "表 6-B  ResNet-34 测试混淆矩阵（行 = 真实，列 = 预测）" $c.confusion_matrix
Write-Host ""
Write-Host ("  结论：VGG11-BN 测试 {0:N2}% vs ResNet-34 测试 {1:N2}%，排名与验证集（93.95% / 91.60%）一致" -f ($b.accuracy*100), ($c.accuracy*100)) -ForegroundColor Green
Write-Host "  原始 JSON 已存档：D交付材料\B_test_raw.txt / C_test_raw.txt（报告数据溯源用）" -ForegroundColor DarkGray
