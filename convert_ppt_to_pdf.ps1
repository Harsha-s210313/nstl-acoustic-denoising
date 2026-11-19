$pptxPath = "C:\Users\HARSHA\Documents\NSTL_Acoustic_Denoising_Project_Review.pptx"
$pdfPath  = "C:\Users\HARSHA\Documents\NSTL_Acoustic_Denoising_Project_Review.pdf"

try {
    $ppt = New-Object -ComObject PowerPoint.Application
    $pres = $ppt.Presentations.Open($pptxPath, 2, 0, 0) # 2 = ReadOnly, 0 = Untitled, 0 = WithWindow False
    $pres.SaveAs($pdfPath, 32) # 32 = ppSaveAsPDF
    $pres.Close()
    $ppt.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($ppt) | Out-Null
    Write-Host "Successfully generated PDF: $pdfPath"
} catch {
    Write-Host "PowerPoint COM Error: $_"
}
