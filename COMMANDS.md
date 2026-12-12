# Common Commands

## Start the dev server (do this every time, in this order)

```powershell
.\venv\Scripts\Activate.ps1
python -m uvicorn app.main:app --reload
```
http://127.0.0.1:8000/docs
Confirm the venv is active before running uvicorn — your prompt must show
`(venv)` at the start, e.g.:

```
(venv) PS C:\Users\priya.a\system-design-helper-ai>
```

If it doesn't show `(venv)`, uvicorn will silently run against the global
Python install instead of the project's venv, and imports like
`from google import genai` will fail with:

```
ImportError: cannot import name 'genai' from 'google' (unknown location)
```

If activation fails with a script-execution error, run once (per user, one-time setup):

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

## Stop the server properly

Press `Ctrl+C` in the server's terminal and **wait** for it to fully exit
before closing the window or starting another instance. Closing the
terminal abruptly can leave orphaned processes holding port 8000.

## If port 8000 is stuck / "address already in use"

Find and kill whatever is listening on port 8000:

```powershell
netstat -ano | findstr :8000
taskkill /PID <pid> /F
```

Kill all python.exe processes system-wide (use with caution — this kills
ALL Python processes on the machine, not just this project):

```powershell
taskkill /IM python.exe /F
```

## Quick health check

```powershell
curl http://localhost:8000/api/v1/health
```

## Test the /ask endpoint

```powershell
curl -X POST http://localhost:8000/api/v1/ask -H "Content-Type: application/json" -d "{\"question\": \"What is a load balancer?\"}"
```

## Verify which Python/packages are actually active

```powershell
python -c "import sys; print(sys.executable)"
```

This should print a path inside `venv\Scripts\python.exe`. If it prints a
path under `AppData\Local\Programs\Python\...` instead, the venv is not
activated.

## Install/update dependencies

```powershell
pip install -r requirements.txt
```

(Run only while the venv is activated, so packages install into `venv\`
and not the global Python install.)
