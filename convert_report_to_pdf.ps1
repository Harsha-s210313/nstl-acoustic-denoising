$docxPath = "C:\Users\HARSHA\Documents\NSTL_Acoustic_Denoising_Project_Report.docx"
$pdfUserPath = "C:\Users\HARSHA\Documents\NSTL_Acoustic_Denoising_Project_Report.pdf"
$pdfScratchPath = "C:\Users\HARSHA\.gemini\antigravity\scratch\nstl_acoustic\NSTL_Acoustic_Denoising_Project_Report.pdf"

Write-Host "Starting Word COM automation to convert $docxPath to PDF..."
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$doc = $word.Documents.Open($docxPath)
$wdFormatPDF = 17

Write-Host "Exporting to $pdfUserPath..."
$doc.SaveAs([ref]$pdfUserPath, [ref]$wdFormatPDF)
$doc.Close()
$word.Quit()
[System.Runtime.Interopservices.Marshal]::ReleaseComObject($word) | Out-Null

Copy-Item -Path $pdfUserPath -Destination $pdfScratchPath -Force
Write-Host "Successfully generated and copied PDF to both target destinations!"
