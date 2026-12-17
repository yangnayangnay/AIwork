Write-Host ""
Write-Host "  表 5  入选权重的最终测试结果" -ForegroundColor White
Write-Host "  测试集：2,000 张（猫 1,000 / 狗 1,000）· 单次前向 · CPU" -ForegroundColor DarkGray
Write-Host ""
$f5 = "  {0,-24} {1,17} {2,11}"
Write-Host ($f5 -f "Model", "Correct / Total", "Accuracy")
Write-Host ($f5 -f "VGG11-BN 96x96 (B)", "1,861 / 2,000", "93.05 %")
Write-Host ($f5 -f "ResNet-34 + Cutout (C)", "1,825 / 2,000", "91.25 %")

Write-Host ""
Write-Host "  表 6-A  VGG11-BN 测试混淆矩阵（行 = 真实，列 = 预测）" -ForegroundColor White
$f6 = "  {0,-10} {1,10} {2,10}"
Write-Host ($f6 -f "", "pred cat", "pred dog")
Write-Host ($f6 -f "real cat", 924, 76)
Write-Host ($f6 -f "real dog", 63, 937)

Write-Host ""
Write-Host "  表 6-B  ResNet-34 测试混淆矩阵（行 = 真实，列 = 预测）" -ForegroundColor White
Write-Host ($f6 -f "", "pred cat", "pred dog")
Write-Host ($f6 -f "real cat", 926, 74)
Write-Host ($f6 -f "real dog", 101, 899)

Write-Host ""
Write-Host "  结论：VGG11-BN 93.05% > ResNet-34 91.25%，与验证集排名一致" -ForegroundColor Green
