#!/bin/bash

# stratify — Multi-Service Startup Script (Bash)

echo "🌊 Initializing stratify System..."

# 1. Start Python ML Bridge
echo "🐍 Starting Python ML Bridge..."
python -m api.bridge &
PYTHON_PID=$!

# 2. Start Go API Gateway
echo "🚀 Starting Go API Gateway..."
(cd backend && go run main.go) &
GO_PID=$!

# 3. Start React Frontend
echo "⚛️ Starting React Frontend..."
(cd frontend && npm run dev) &
VITE_PID=$!

# Handle exit gracefully
function cleanup {
    echo -e "\n🛑 Shutting down services..."
    kill $PYTHON_PID $GO_PID $VITE_PID 2>/dev/null
    exit
}

trap cleanup SIGINT SIGTERM EXIT

echo -e "\n✅ All services are starting!"
echo "--------------------------------------------------"
echo "🐍 Python Bridge:  http://localhost:9090"
echo "🚀 Go Backend:      http://localhost:8080"
echo "⚛️  React Frontend:  http://localhost:5173"
echo "--------------------------------------------------"
echo "Press Ctrl+C to stop all services."

wait
