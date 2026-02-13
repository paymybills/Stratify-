# stratify — Multi-Service Startup Script (PowerShell)

Write-Host "🌊 Initializing stratify System..." -ForegroundColor Cyan

# 1. Start Python ML Bridge
Write-Host "🐍 Starting Python ML Bridge..." -ForegroundColor Green
$pythonProc = Start-Process python -ArgumentList "-m api.bridge" -NoNewWindow -PassThru

# 2. Start Go API Gateway
Write-Host "🚀 Starting Go API Gateway..." -ForegroundColor Green
$goProc = Start-Process powershell -ArgumentList "-Command cd backend; go run main.go" -NoNewWindow -PassThru

# 3. Start React Frontend
Write-Host "⚛️ Starting React Frontend..." -ForegroundColor Green
$viteProc = Start-Process powershell -ArgumentList "-Command cd frontend; npm run dev" -NoNewWindow -PassThru

Write-Host "`n✅ All services are starting!" -ForegroundColor Yellow
Write-Host "--------------------------------------------------"
Write-Host "🐍 Python Bridge:  http://localhost:9090"
Write-Host "🚀 Go Backend:      http://localhost:8080"
Write-Host "⚛️  React Frontend:  http://localhost:5173"
Write-Host "--------------------------------------------------"
Write-Host "Waiting for services... Press Ctrl+C to exit."

try {
    Wait-Process -Id $pythonProc.Id, $goProc.Id, $viteProc.Id
} finally {
    Write-Host "`n🛑 Shutting down services..." -ForegroundColor Red
    Stop-Process -Id $pythonProc.Id, $goProc.Id, $viteProc.Id -Force -ErrorAction SilentlyContinue
}
