#!/bin/bash

# Automatically terminate background processes when this script exits/is stopped
trap "kill 0" EXIT

echo "🚀 Starting backend server..."
cd backend
source ../.venv/bin/activate
python app.py &
BACKEND_PID=$!

echo "🚀 Starting frontend React application..."
cd ../frontend
npm start &
FRONTEND_PID=$!

# Wait for both processes
wait $BACKEND_PID $FRONTEND_PID
