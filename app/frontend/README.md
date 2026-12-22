# NAGA Rulebook Assistant UI

## Run locally

In terminal 1, start Chroma and the FastAPI backend:

```bash
cd /Users/gavinmilligan/Documents/AI-Knowledge-Engineer
chroma run --path app/DB --port 8001
```

In terminal 2:

```bash
cd /Users/gavinmilligan/Documents/AI-Knowledge-Engineer
uvicorn app.main:app --reload --port 8000
```

In terminal 3:

```bash
cd /Users/gavinmilligan/Documents/AI-Knowledge-Engineer/app/frontend
npm install
npm run dev
```

Open <http://127.0.0.1:5173>.

The Vite proxy sends `/api/*` requests to FastAPI at `http://127.0.0.1:8000`.
